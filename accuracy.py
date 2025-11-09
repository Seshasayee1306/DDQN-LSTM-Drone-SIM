import os
import math
import random
from collections import namedtuple, deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import warnings

warnings.filterwarnings('ignore')

# -----------------------------
# Repro & device
# -----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# -----------------------------
# Config / Hyperparams
# -----------------------------
CSV_PATH = "uav_dataset_with_directions.csv"
SEQ_LEN = 8
N_OBSTACLE_ACTIONS = 2
N_DIRECTION_ACTIONS = 4
N_ACTIONS = N_OBSTACLE_ACTIONS * N_DIRECTION_ACTIONS

BATCH_SIZE = 128
GAMMA = 0.99
LR = 3e-4
REPLAY_CAPACITY = 40000  # Increased
MIN_REPLAY_SIZE = 3000  # Increased for more balanced initial buffer
TRAINING_STEPS = 20000  # Increased
TARGET_UPDATE_EVERY = 500
SOFT_TAU = 0.01
ALPHA = 0.6
BETA_START = 0.4
BETA_FRAMES = TRAINING_STEPS
EPS_PRIO = 1e-6
MODEL_PATH = "ddqn_lstm_directions.pth"
PLOT_DIR = "training_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Direction mapping
DIRECTION_MAP = {0: "FORWARD", 1: "LEFT", 2: "RIGHT", 3: "UP"}
DIRECTION_COLUMNS = ['direction_forward', 'direction_left', 'direction_right', 'direction_up']

Transition = namedtuple("Transition", ("state_seq", "action", "reward", "next_state_seq", "done"))


# -----------------------------
# Enhanced Dueling LSTM DQN
# -----------------------------
class DuelingLSTMDQN(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, action_dim=N_ACTIONS, num_layers=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, dropout=0.2, bidirectional=False)

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.feature_net = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        nn.init.constant_(param.data, 0)
                        if len(param.data) > 1:
                            param.data[self.hidden_dim:2 * self.hidden_dim] = 1

    def forward(self, x, hidden=None):
        batch_size, seq_len, input_dim = x.size()

        lstm_out, (hn, cn) = self.lstm(x, hidden)

        attention_weights = torch.softmax(
            self.attention(lstm_out).squeeze(-1), dim=1
        )

        attended_out = torch.bmm(
            attention_weights.unsqueeze(1), lstm_out
        ).squeeze(1)

        features = self.feature_net(attended_out)

        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values, (hn, cn)


# -----------------------------
# Balanced Prioritized Replay
# -----------------------------
class BalancedPrioritizedReplay:
    """Replay buffer that maintains balance across direction classes"""

    def __init__(self, capacity, alpha=ALPHA, n_direction_classes=4):
        self.capacity = capacity
        self.alpha = alpha
        self.n_direction_classes = n_direction_classes

        # Separate buffers for each direction class
        self.buffers = [[] for _ in range(n_direction_classes)]
        self.priorities = [np.zeros((capacity // n_direction_classes,), dtype=np.float32)
                           for _ in range(n_direction_classes)]
        self.positions = [0] * n_direction_classes

    def push(self, transition, direction_class):
        """Store transition in the appropriate direction buffer"""
        max_prio = self.priorities[direction_class].max() if self.buffers[direction_class] else 1.0

        buffer = self.buffers[direction_class]
        pos = self.positions[direction_class]
        capacity_per_class = self.capacity // self.n_direction_classes

        if len(buffer) < capacity_per_class:
            buffer.append(transition)
        else:
            buffer[pos] = transition

        self.priorities[direction_class][pos] = max_prio
        self.positions[direction_class] = (pos + 1) % capacity_per_class

    def __len__(self):
        return sum(len(buf) for buf in self.buffers)

    def sample(self, batch_size, beta):
        """Sample balanced batches across direction classes"""
        samples_per_class = batch_size // self.n_direction_classes

        all_samples = []
        all_indices = []
        all_weights = []
        all_classes = []

        for direction_class in range(self.n_direction_classes):
            buffer = self.buffers[direction_class]
            if len(buffer) == 0:
                continue

            prios = self.priorities[direction_class][:len(buffer)]

            probs = prios ** self.alpha
            probs /= probs.sum() + 1e-8

            n_samples = min(samples_per_class, len(buffer))
            indices = np.random.choice(len(buffer), n_samples, p=probs, replace=False)

            samples = [buffer[i] for i in indices]

            total = len(buffer)
            weights = (total * probs[indices]) ** (-beta)
            weights /= weights.max() + 1e-8

            all_samples.extend(samples)
            all_indices.extend([(direction_class, idx) for idx in indices])
            all_weights.extend(weights)
            all_classes.extend([direction_class] * n_samples)

        # Convert to tensors
        state_seqs = torch.FloatTensor(np.array([s.state_seq for s in all_samples])).to(DEVICE)
        actions = torch.LongTensor([s.action for s in all_samples]).to(DEVICE)
        rewards = torch.FloatTensor([s.reward for s in all_samples]).to(DEVICE)
        next_state_seqs = torch.FloatTensor(np.array([s.next_state_seq for s in all_samples])).to(DEVICE)
        dones = torch.FloatTensor([s.done for s in all_samples]).to(DEVICE)

        return (state_seqs, actions, rewards, next_state_seqs, dones,
                all_indices, torch.FloatTensor(all_weights).to(DEVICE))

    def update_priorities(self, indices, priorities):
        """Update priorities for sampled transitions"""
        for (direction_class, idx), pr in zip(indices, priorities):
            self.priorities[direction_class][idx] = pr + EPS_PRIO


# -----------------------------
# Action Encoding/Decoding
# -----------------------------
def encode_combined_action(obstacle_action, direction_action):
    return obstacle_action * N_DIRECTION_ACTIONS + direction_action


def decode_combined_action(combined_action):
    obstacle_action = combined_action // N_DIRECTION_ACTIONS
    direction_action = combined_action % N_DIRECTION_ACTIONS
    return obstacle_action, direction_action


# -----------------------------
# Data Preprocessing with Class Weights
# -----------------------------
def load_and_preprocess_data(csv_path, seq_len=SEQ_LEN):
    print("Loading dataset...")
    df = pd.read_csv(csv_path)

    feature_columns = [
        'imu_acc_x_t0', 'imu_acc_y_t0', 'imu_acc_z_t0',
        'imu_gyro_x_t0', 'imu_gyro_y_t0', 'imu_gyro_z_t0',
        'altitude_t-1', 'lidar_distance_t-1', 'speed_t-1',
        'wind_speed_t-1', 'battery_level_t-1',
        'direction_forward', 'direction_left', 'direction_right', 'direction_up'
    ]

    target_columns = [
        'obstacle_detected_t-1',
        'direction_forward_t-1', 'direction_left_t-1', 'direction_right_t-1', 'direction_up_t-1'
    ]

    missing_cols = [col for col in feature_columns + target_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    X = df[feature_columns].astype(float)
    X = X.fillna(method='ffill').fillna(X.mean())

    y_obstacle = df['obstacle_detected_t-1'].astype(int)
    y_directions = df[
        ['direction_forward_t-1', 'direction_left_t-1', 'direction_right_t-1', 'direction_up_t-1']].astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    states = []
    obstacle_targets = []
    direction_targets = []

    for i in range(seq_len, len(df) - 1):
        seq = X_scaled[i - seq_len:i]
        states.append(seq.astype(np.float32))
        obstacle_targets.append(int(y_obstacle.iloc[i]))
        direction_targets.append(y_directions.iloc[i].values.astype(int))

    states = np.stack(states, axis=0)
    obstacle_targets = np.array(obstacle_targets, dtype=np.int64)
    direction_targets = np.array(direction_targets, dtype=np.int64)

    # Compute class weights for balanced learning
    direction_indices = np.argmax(direction_targets, axis=1)
    direction_weights = compute_class_weight('balanced',
                                             classes=np.unique(direction_indices),
                                             y=direction_indices)

    print(f"Preprocessed data:")
    print(f"  Samples: {states.shape[0]}")
    print(f"  Sequence length: {states.shape[1]}")
    print(f"  Features: {states.shape[2]}")
    print(f"  Obstacle distribution: {np.bincount(obstacle_targets)}")

    direction_counts = np.sum(direction_targets, axis=0)
    print("  Direction distribution:")
    for i, (name, count) in enumerate(zip(['Forward', 'Left', 'Right', 'Up'], direction_counts)):
        print(f"    {name}: {count} ({count / len(direction_targets) * 100:.1f}%) - Weight: {direction_weights[i]:.3f}")

    return states, obstacle_targets, direction_targets, feature_columns, scaler, direction_weights


# -----------------------------
# Enhanced Reward Functions
# -----------------------------
def compute_direction_reward(predicted_direction, true_direction, obstacle_detected,
                             lidar_distance, direction_weights):
    """Compute class-weighted reward for direction prediction"""
    base_reward = 0

    # Apply stronger weight multiplier for minority classes
    weight_multiplier = 1.0 + (direction_weights[predicted_direction] - 1.0) * 1.5

    # Weight-adjusted correctness reward
    if predicted_direction == true_direction:
        base_reward += 3.0 * weight_multiplier  # Increased from 2.0
    else:
        # Heavier penalty for getting minority classes wrong
        base_reward -= 2.0 * direction_weights[true_direction]

    # Safety considerations
    if obstacle_detected:
        if predicted_direction == 0:
            base_reward -= 5.0
            if lidar_distance < 5:
                base_reward -= 3.0
        elif predicted_direction in [1, 2, 3]:
            base_reward += 3.0  # Increased safety bonus
    else:
        if predicted_direction == 0:
            base_reward += 1.0
        elif predicted_direction in [1, 2, 3]:
            # Give slight bonus even when forward is correct, to encourage variety
            base_reward += 0.3

    return base_reward


def compute_enhanced_reward(obstacle_action, direction_action, true_obstacle, true_directions,
                            lidar_distance, direction_weights):
    """Combined reward with class balancing"""
    true_direction = np.argmax(true_directions)

    # Obstacle detection rewards
    if obstacle_action == true_obstacle == 1:
        obstacle_reward = 3.0
    elif obstacle_action == true_obstacle == 0:
        obstacle_reward = 1.5
    elif obstacle_action == 1 and true_obstacle == 0:
        obstacle_reward = -2.5
    elif obstacle_action == 0 and true_obstacle == 1:
        obstacle_reward = -5.0

    # Direction prediction reward with class weights
    direction_reward = compute_direction_reward(direction_action, true_direction,
                                                true_obstacle, lidar_distance, direction_weights)

    # Balanced combination
    total_reward = obstacle_reward * 0.6 + direction_reward * 0.4

    # Strategic bonuses
    if obstacle_action == true_obstacle:
        if true_obstacle == 1 and direction_action != 0:
            total_reward += 2.5
        elif true_obstacle == 0 and direction_action == 0:
            total_reward += 0.8

    return np.clip(total_reward, -6.0, 6.0)


# -----------------------------
# DDQN + LSTM Trainer with Balanced Sampling
# -----------------------------
class DDQNLSTMTrainer:
    def __init__(self, state_dim, action_dim, seq_len, direction_weights):
        self.seq_len = seq_len
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.direction_weights = direction_weights

        self.online_net = DuelingLSTMDQN(state_dim, action_dim=action_dim).to(DEVICE)
        self.target_net = DuelingLSTMDQN(state_dim, action_dim=action_dim).to(DEVICE)
        self.target_net.load_state_dict(self.online_net.state_dict())

        self.optimizer = optim.AdamW(self.online_net.parameters(), lr=LR, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=TRAINING_STEPS)

        # Use balanced replay buffer
        self.replay_buffer = BalancedPrioritizedReplay(REPLAY_CAPACITY)
        self.beta = BETA_START
        self.step_count = 0

        self.losses = []
        self.rewards = []
        self.obstacle_accuracies = []
        self.direction_accuracies = []
        self.epsilon_history = []

        print(f"Initialized trainer with state_dim: {state_dim}, action_dim: {action_dim}")
        print(f"Direction weights: {direction_weights}")

    def select_action(self, state_seq, epsilon, use_boltzmann=False, temperature=1.0):
        """Enhanced action selection with optional Boltzmann exploration"""
        if random.random() < epsilon:
            if use_boltzmann:
                # Boltzmann exploration for better minority class sampling
                self.online_net.eval()
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state_seq).unsqueeze(0).to(DEVICE)
                    q_values, _ = self.online_net(state_tensor)
                    q_values = q_values.cpu().numpy()[0]

                    # Check for NaN or Inf
                    if np.any(np.isnan(q_values)) or np.any(np.isinf(q_values)):
                        return random.randrange(self.action_dim)

                    # Apply temperature scaling with numerical stability
                    q_values = np.clip(q_values, -10, 10)  # Clip to prevent overflow
                    q_values = q_values - np.max(q_values)  # Subtract max for stability
                    probs = np.exp(q_values / temperature)
                    probs_sum = probs.sum()

                    # Handle edge cases
                    if probs_sum == 0 or np.isnan(probs_sum) or np.isinf(probs_sum):
                        return random.randrange(self.action_dim)

                    probs /= probs_sum

                    # Final check for valid probabilities
                    if np.any(np.isnan(probs)) or np.any(probs < 0):
                        return random.randrange(self.action_dim)

                    return np.random.choice(self.action_dim, p=probs)
            else:
                return random.randrange(self.action_dim)

        self.online_net.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_seq).unsqueeze(0).to(DEVICE)
            q_values, _ = self.online_net(state_tensor)

            # Check for NaN
            if torch.any(torch.isnan(q_values)):
                return random.randrange(self.action_dim)

            return int(q_values.argmax(dim=1).item())

    def store_transition(self, transition, direction_class):
        """Store transition in appropriate direction buffer"""
        self.replay_buffer.push(transition, direction_class)

    def update_network(self):
        if len(self.replay_buffer) < MIN_REPLAY_SIZE:
            return None

        self.step_count += 1
        self.beta = min(1.0, BETA_START + (1.0 - BETA_START) * (self.step_count / BETA_FRAMES))

        (states, actions, rewards, next_states, dones,
         indices, weights) = self.replay_buffer.sample(BATCH_SIZE, self.beta)

        self.online_net.train()
        self.target_net.eval()

        current_q_values, _ = self.online_net(states)

        # Check for NaN in forward pass
        if torch.any(torch.isnan(current_q_values)):
            print("Warning: NaN detected in Q-values, skipping update")
            return None

        current_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_online_q, _ = self.online_net(next_states)

            # Check for NaN
            if torch.any(torch.isnan(next_online_q)):
                print("Warning: NaN detected in next Q-values, skipping update")
                return None

            next_actions = next_online_q.argmax(dim=1, keepdim=True)

            next_target_q, _ = self.target_net(next_states)
            next_q = next_target_q.gather(1, next_actions).squeeze(1)

            target_q = rewards + (1 - dones) * GAMMA * next_q

            # Clip target Q-values for stability
            target_q = torch.clamp(target_q, -10, 10)

        td_errors = (current_q - target_q).abs().detach().cpu().numpy()

        # Check for NaN in TD errors
        if np.any(np.isnan(td_errors)):
            print("Warning: NaN detected in TD errors, skipping update")
            return None

        self.replay_buffer.update_priorities(indices, td_errors + EPS_PRIO)

        # Compute base loss
        base_loss = nn.HuberLoss(reduction='none')(current_q, target_q)

        # Add focal loss style weighting to focus on hard examples
        # This helps with minority classes that are harder to predict
        focal_weights = torch.pow(1.0 - torch.exp(-base_loss), 2.0)  # Focal loss inspired

        loss = (weights * focal_weights * base_loss).mean()

        # Check for NaN loss
        if torch.isnan(loss):
            print("Warning: NaN loss detected, skipping update")
            return None

        self.optimizer.zero_grad()
        loss.backward()

        # Check for NaN gradients
        has_nan_grad = False
        for param in self.online_net.parameters():
            if param.grad is not None and torch.any(torch.isnan(param.grad)):
                has_nan_grad = True
                break

        if has_nan_grad:
            print("Warning: NaN gradients detected, skipping update")
            self.optimizer.zero_grad()
            return None

        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.scheduler.step()

        self.soft_update_target_network()

        self.losses.append(loss.item())
        self.rewards.append(rewards.mean().item())

        return loss.item()

    def soft_update_target_network(self):
        for target_param, online_param in zip(self.target_net.parameters(), self.online_net.parameters()):
            target_param.data.copy_(
                target_param.data * (1.0 - SOFT_TAU) + online_param.data * SOFT_TAU
            )

    def hard_update_target_network(self):
        self.target_net.load_state_dict(self.online_net.state_dict())

    def evaluate(self, test_states, test_obstacle_labels, test_direction_labels, n_samples=1000):
        self.online_net.eval()

        obstacle_preds = []
        direction_preds = []
        obstacle_trues = []
        direction_trues = []

        n_samples = min(n_samples, len(test_states))

        with torch.no_grad():
            for i in range(n_samples):
                state_tensor = torch.FloatTensor(test_states[i]).unsqueeze(0).to(DEVICE)
                q_values, _ = self.online_net(state_tensor)
                combined_action = int(q_values.argmax(dim=1).item())

                pred_obstacle, pred_direction = decode_combined_action(combined_action)
                obstacle_preds.append(pred_obstacle)
                direction_preds.append(pred_direction)

                true_obstacle = test_obstacle_labels[i]
                true_direction = np.argmax(test_direction_labels[i])
                obstacle_trues.append(true_obstacle)
                direction_trues.append(true_direction)

        obstacle_acc = accuracy_score(obstacle_trues, obstacle_preds)
        direction_acc = accuracy_score(direction_trues, direction_preds)

        obstacle_cm = confusion_matrix(obstacle_trues, obstacle_preds, labels=[0, 1])
        direction_cm = confusion_matrix(direction_trues, direction_preds, labels=[0, 1, 2, 3])

        return obstacle_acc, direction_acc, obstacle_cm, direction_cm

    def save_model(self, path):
        checkpoint = {
            'online_net_state_dict': self.online_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'step_count': self.step_count,
            'losses': self.losses,
            'rewards': self.rewards,
            'obstacle_accuracies': self.obstacle_accuracies,
            'direction_accuracies': self.direction_accuracies,
            'epsilon_history': self.epsilon_history,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'seq_len': self.seq_len,
            'direction_weights': self.direction_weights.tolist() if isinstance(self.direction_weights,
                                                                               np.ndarray) else self.direction_weights
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load_model(self, path):
        if not os.path.exists(path):
            print(f"Model file {path} not found. Starting from scratch.")
            return False

        try:
            # Use weights_only=False for backward compatibility
            checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)

            if 'online_net_state_dict' in checkpoint:
                self.online_net.load_state_dict(checkpoint['online_net_state_dict'])
                self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                self.step_count = checkpoint['step_count']
                self.losses = checkpoint['losses']
                self.rewards = checkpoint['rewards']
                self.obstacle_accuracies = checkpoint.get('obstacle_accuracies', [])
                self.direction_accuracies = checkpoint.get('direction_accuracies', [])
                self.epsilon_history = checkpoint.get('epsilon_history', [])
            elif 'model_state_dict' in checkpoint:
                self.online_net.load_state_dict(checkpoint['model_state_dict'])
                self.target_net.load_state_dict(checkpoint['model_state_dict'])
                if 'optimizer_state_dict' in checkpoint:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            else:
                self.online_net.load_state_dict(checkpoint)
                self.target_net.load_state_dict(checkpoint)

            print(f"Model successfully loaded from {path}")
            return True

        except Exception as e:
            print(f"Error loading model from {path}: {e}")
            print("Starting from scratch...")
            return False


# -----------------------------
# Training Loop
# -----------------------------
def main():
    print("Starting Enhanced DDQN + LSTM Training with Balanced Sampling")

    # Load and preprocess data
    states, obstacle_labels, direction_labels, feature_columns, scaler, direction_weights = load_and_preprocess_data(
        CSV_PATH)
    n_samples, seq_len, n_features = states.shape

    # Create transitions with direction class information
    print("Creating training transitions...")
    transitions = []
    direction_classes = []

    for i in range(len(states) - 1):
        current_state = states[i]
        next_state = states[i + 1]

        true_obstacle = obstacle_labels[i]
        true_direction = np.argmax(direction_labels[i])
        combined_action = encode_combined_action(true_obstacle, true_direction)

        lidar_distance = current_state[-1, 7]

        reward = compute_enhanced_reward(
            true_obstacle, true_direction,
            true_obstacle, direction_labels[i],
            lidar_distance, direction_weights
        )

        done = 0.0

        transitions.append(Transition(current_state, combined_action, reward, next_state, done))
        direction_classes.append(true_direction)

    # Split data
    split_idx = int(0.8 * len(transitions))
    train_transitions = transitions[:split_idx]
    train_direction_classes = direction_classes[:split_idx]
    test_transitions = transitions[split_idx:]

    test_states = [t.state_seq for t in test_transitions]
    test_obstacle_labels = [obstacle_labels[split_idx + i] for i in range(len(test_transitions))]
    test_direction_labels = [direction_labels[split_idx + i] for i in range(len(test_transitions))]

    print(f"Training transitions: {len(train_transitions)}")
    print(f"Test transitions: {len(test_transitions)}")

    # Initialize trainer with direction weights
    trainer = DDQNLSTMTrainer(state_dim=n_features, action_dim=N_ACTIONS,
                              seq_len=seq_len, direction_weights=direction_weights)

    model_loaded = trainer.load_model(MODEL_PATH)

    # Pre-fill replay buffer with balanced samples
    print("Filling replay buffer with balanced samples...")

    # Group transitions by direction class
    direction_class_groups = {0: [], 1: [], 2: [], 3: []}
    for trans, dir_class in zip(train_transitions, train_direction_classes):
        direction_class_groups[dir_class].append(trans)

    print("Direction class counts in training:")
    for dir_class, trans_list in direction_class_groups.items():
        print(f"  {DIRECTION_MAP[dir_class]}: {len(trans_list)}")

    # Fill buffer with balanced sampling - oversample minority classes
    samples_per_class = MIN_REPLAY_SIZE // 4
    for dir_class in range(4):
        class_transitions = direction_class_groups[dir_class]
        if len(class_transitions) > 0:
            # Sample with replacement if needed to ensure equal representation
            n_samples = min(samples_per_class, len(class_transitions))
            sampled_indices = np.random.choice(len(class_transitions), n_samples,
                                               replace=(len(class_transitions) < samples_per_class))
            for idx in sampled_indices:
                trainer.store_transition(class_transitions[idx], dir_class)

    print(f"Replay buffer size: {len(trainer.replay_buffer)}")
    print(f"Buffer distribution: {[len(buf) for buf in trainer.replay_buffer.buffers]}")

    # Training parameters
    epsilon_start = 1.0
    epsilon_end = 0.05  # Slightly higher to encourage exploration
    epsilon_decay = 12000
    best_combined_acc = 0.0
    use_boltzmann = True  # Enable Boltzmann exploration
    temperature = 2.0  # Initial temperature

    print("\nStarting training...")
    print("Step | Epsilon | Temp | Loss | Obstacle Acc | Direction Acc | Combined Acc")
    print("-" * 80)

    # Training loop
    for step in range(trainer.step_count, TRAINING_STEPS):
        # Epsilon decay
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * \
                  math.exp(-1. * step / epsilon_decay)

        # Temperature decay for Boltzmann exploration
        temperature = max(0.5, 2.0 * math.exp(-1. * step / epsilon_decay))

        trainer.epsilon_history.append(epsilon)

        # Sample a random transition with minority class bias
        if len(train_transitions) > 0:
            # Use weighted sampling to oversample minority classes
            if random.random() < 0.4:  # 40% of time, specifically sample minority classes
                minority_classes = [1, 2, 3]  # Left, Right, Up
                target_class = random.choice(minority_classes)

                # Find transitions with this direction class
                candidate_indices = [i for i, dc in enumerate(train_direction_classes) if dc == target_class]
                if len(candidate_indices) > 0:
                    idx = random.choice(candidate_indices)
                else:
                    idx = random.randint(0, len(train_transitions) - 2)
            else:
                idx = random.randint(0, len(train_transitions) - 2)

            state = train_transitions[idx].state_seq

            # Enhanced action selection
            action = trainer.select_action(state, epsilon, use_boltzmann, temperature)

            next_state = train_transitions[idx + 1].state_seq

            current_obstacle, current_direction = decode_combined_action(action)
            true_obstacle = obstacle_labels[idx]

            lidar_distance = state[-1, 7]

            reward = compute_enhanced_reward(
                current_obstacle, current_direction,
                true_obstacle, direction_labels[idx],
                lidar_distance, direction_weights
            )

            done = 0.0

            transition = Transition(state, action, reward, next_state, done)
            trainer.store_transition(transition, train_direction_classes[idx])

        # Update network
        loss = trainer.update_network()

        # Hard target update
        if step % TARGET_UPDATE_EVERY == 0 and step > 0:
            trainer.hard_update_target_network()

        # Evaluation with detailed per-class metrics
        if step % 500 == 0 and step > 0:
            obstacle_acc, direction_acc, obs_cm, dir_cm = trainer.evaluate(
                test_states, test_obstacle_labels, test_direction_labels, n_samples=500
            )
            combined_acc = (obstacle_acc + direction_acc) / 2

            trainer.obstacle_accuracies.append(obstacle_acc)
            trainer.direction_accuracies.append(direction_acc)

            avg_loss = np.mean(trainer.losses[-100:]) if len(trainer.losses) > 100 else np.mean(
                trainer.losses) if trainer.losses else 0

            print(f"{step:5d} | {epsilon:7.3f} | {temperature:4.2f} | {avg_loss:6.3f} | "
                  f"{obstacle_acc:12.3f} | {direction_acc:13.3f} | {combined_acc:12.3f}")

            # Print per-class direction accuracies
            if step % 2000 == 0:
                print("  Per-class direction breakdown:")
                for i in range(4):
                    class_total = dir_cm[i].sum()
                    class_correct = dir_cm[i][i]
                    class_acc = class_correct / class_total if class_total > 0 else 0
                    print(f"    {DIRECTION_MAP[i]:8}: {class_acc:.3f} ({class_correct}/{class_total})")

            if combined_acc > best_combined_acc:
                best_combined_acc = combined_acc
                trainer.save_model(MODEL_PATH)
                print(f"✓ New best model saved with combined accuracy: {best_combined_acc:.3f}")

    # Final evaluation
    print("\nFinal Evaluation...")
    trainer.load_model(MODEL_PATH)

    obstacle_acc, direction_acc, obstacle_cm, direction_cm = trainer.evaluate(
        test_states, test_obstacle_labels, test_direction_labels
    )

    print(f"\n=== FINAL RESULTS ===")
    print(f"Obstacle Detection Accuracy: {obstacle_acc:.4f}")
    print(f"Direction Prediction Accuracy: {direction_acc:.4f}")
    print(f"Combined Accuracy: {(obstacle_acc + direction_acc) / 2:.4f}")
    print(f"\nObstacle Confusion Matrix:\n{obstacle_cm}")
    print(f"\nDirection Confusion Matrix:")
    print("             Pred_Forward  Pred_Left  Pred_Right  Pred_Up")
    for i, label in enumerate(['True_Forward', 'True_Left', 'True_Right', 'True_Up']):
        print(f"{label:12} {direction_cm[i]}")

    # Per-class metrics
    print("\nPer-Class Direction Metrics:")
    direction_trues = [np.argmax(test_direction_labels[i]) for i in range(len(test_direction_labels))]
    direction_preds = []

    with torch.no_grad():
        for i in range(len(test_states)):
            state_tensor = torch.FloatTensor(test_states[i]).unsqueeze(0).to(DEVICE)
            q_values, _ = trainer.online_net(state_tensor)
            combined_action = int(q_values.argmax(dim=1).item())
            _, pred_direction = decode_combined_action(combined_action)
            direction_preds.append(pred_direction)

    for i, direction_name in enumerate(['Forward', 'Left', 'Right', 'Up']):
        true_positives = sum((t == i and p == i) for t, p in zip(direction_trues, direction_preds))
        false_positives = sum((t != i and p == i) for t, p in zip(direction_trues, direction_preds))
        false_negatives = sum((t == i and p != i) for t, p in zip(direction_trues, direction_preds))

        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        print(f"  {direction_name:8} - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")

    # Plot training results
    plot_training_results(trainer, PLOT_DIR)


def plot_training_results(trainer, plot_dir):
    """Plot training statistics"""
    plt.figure(figsize=(15, 10))

    # Plot losses
    plt.subplot(2, 3, 1)
    if trainer.losses:
        plt.plot(trainer.losses, alpha=0.7)
        plt.title('Training Loss')
        plt.xlabel('Update Step')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)

    # Plot rewards
    plt.subplot(2, 3, 2)
    if trainer.rewards:
        plt.plot(trainer.rewards, alpha=0.7, color='orange')
        plt.title('Average Rewards')
        plt.xlabel('Update Step')
        plt.ylabel('Reward')
        plt.grid(True, alpha=0.3)

    # Plot epsilon
    plt.subplot(2, 3, 3)
    if trainer.epsilon_history:
        plt.plot(trainer.epsilon_history, alpha=0.7, color='green')
        plt.title('Epsilon Decay')
        plt.xlabel('Training Step')
        plt.ylabel('Epsilon')
        plt.grid(True, alpha=0.3)

    # Plot accuracies
    plt.subplot(2, 3, 4)
    if trainer.obstacle_accuracies:
        steps = range(0, len(trainer.obstacle_accuracies) * 500, 500)
        plt.plot(steps, trainer.obstacle_accuracies, label='Obstacle Acc', marker='o')
        plt.plot(steps, trainer.direction_accuracies, label='Direction Acc', marker='s')
        plt.title('Validation Accuracies')
        plt.xlabel('Training Step')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)

    # Plot combined accuracy
    plt.subplot(2, 3, 5)
    if trainer.obstacle_accuracies and trainer.direction_accuracies:
        combined_acc = [(o + d) / 2 for o, d in zip(trainer.obstacle_accuracies, trainer.direction_accuracies)]
        plt.plot(steps, combined_acc, label='Combined Acc', color='red', marker='^')
        plt.title('Combined Accuracy')
        plt.xlabel('Training Step')
        plt.ylabel('Accuracy')
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'training_progress.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Training plots saved to {plot_dir}")


# -----------------------------
# Prediction Function
# -----------------------------
def load_trained_model(model_path, state_dim, action_dim=N_ACTIONS):
    """Load a trained model for inference"""
    model = DuelingLSTMDQN(input_dim=state_dim, action_dim=action_dim).to(DEVICE)

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)

        if 'online_net_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['online_net_state_dict'])
        elif 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.eval()
        print(f"Model loaded from {model_path}")
        return model
    else:
        raise FileNotFoundError(f"Model file {model_path} not found")


def predict_obstacle_and_direction(model, sensor_sequence, scaler, seq_len=SEQ_LEN):
    """Make predictions on new sensor data"""
    model.eval()

    if len(sensor_sequence) != seq_len:
        raise ValueError(f"Expected sequence length {seq_len}, got {len(sensor_sequence)}")

    sensor_scaled = scaler.transform(sensor_sequence)
    sensor_tensor = torch.FloatTensor(sensor_scaled).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        q_values, _ = model(sensor_tensor)
        combined_action = int(q_values.argmax(dim=1).item())

        obstacle_pred, direction_pred = decode_combined_action(combined_action)
        direction_name = DIRECTION_MAP[direction_pred]

        q_values_np = q_values.cpu().numpy()[0]
        confidence = np.max(softmax(q_values_np))

    return obstacle_pred, direction_pred, direction_name, confidence


def softmax(x):
    """Compute softmax values for confidence estimation"""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


# -----------------------------
# Example usage for inference
# -----------------------------
def example_inference():
    """Example of how to use the trained model for inference"""
    try:
        model = load_trained_model(MODEL_PATH, state_dim=15)

        example_sequence = np.random.randn(SEQ_LEN, 15)

        scaler = StandardScaler()
        scaler.fit(np.random.randn(100, 15))

        obstacle, direction_idx, direction_name, confidence = predict_obstacle_and_direction(
            model, example_sequence, scaler
        )

        print(f"Prediction: Obstacle = {'YES' if obstacle else 'NO'}, "
              f"Direction = {direction_name}, Confidence = {confidence:.3f}")
    except Exception as e:
        print(f"Inference error: {e}")


if __name__ == "__main__":
    main()

    # Uncomment to test inference
    # print("\nTesting inference...")
    # example_inference()