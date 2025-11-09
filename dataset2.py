# generate_uav_dataset_with_directions.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os


def generate_complete_uav_dataset(output_path="uav_dataset_with_directions.csv", n_samples=20000):
    """
    Generate a comprehensive UAV dataset with obstacle detection and direction information
    """
    print(f"Generating UAV dataset with {n_samples} samples...")

    # Feature columns
    feature_columns = [
        'imu_acc_x_t0', 'imu_acc_y_t0', 'imu_acc_z_t0',
        'imu_gyro_x_t0', 'imu_gyro_y_t0', 'imu_gyro_z_t0',
        'altitude_t-1', 'lidar_distance_t-1', 'speed_t-1',
        'wind_speed_t-1', 'battery_level_t-1'
    ]

    # Direction columns (one-hot encoded)
    direction_columns = ['direction_forward', 'direction_left', 'direction_right', 'direction_up']

    # All feature columns
    all_feature_columns = feature_columns + direction_columns

    # Target columns
    target_columns = ['obstacle_detected_t-1'] + [f"{col}_t-1" for col in direction_columns]

    # Initialize data dictionary
    data = {col: [] for col in all_feature_columns + target_columns}

    # Generate realistic data with patterns
    for i in range(n_samples):
        # Sensor data with realistic patterns
        data['imu_acc_x_t0'].append(np.random.normal(0, 1.5))
        data['imu_acc_y_t0'].append(np.random.normal(0, 1.5))
        data['imu_acc_z_t0'].append(np.random.normal(-9.8, 0.5))  # Gravity

        data['imu_gyro_x_t0'].append(np.random.normal(0, 0.8))
        data['imu_gyro_y_t0'].append(np.random.normal(0, 0.8))
        data['imu_gyro_z_t0'].append(np.random.normal(0, 0.8))

        data['altitude_t-1'].append(np.random.uniform(50, 200))
        data['lidar_distance_t-1'].append(np.random.uniform(0.5, 100))
        data['speed_t-1'].append(np.random.uniform(0, 25))
        data['wind_speed_t-1'].append(np.random.uniform(0, 12))
        data['battery_level_t-1'].append(np.random.uniform(20, 100))

        # Create realistic patterns between sensor data and directions
        current_speed = data['speed_t-1'][-1]
        lidar_distance = data['lidar_distance_t-1'][-1]
        altitude = data['altitude_t-1'][-1]

        # Direction logic based on sensor readings
        if i > 100:  # Create some temporal patterns
            # Pattern 1: Low lidar distance + high speed → likely to turn
            if lidar_distance < 10 and current_speed > 15:
                # More likely to turn left or right
                direction_pattern = np.random.choice([1, 2], p=[0.5, 0.5])  # left or right
            # Pattern 2: High altitude + normal conditions → likely forward or up
            elif altitude > 150 and current_speed > 10:
                direction_pattern = np.random.choice([0, 3], p=[0.7, 0.3])  # forward or up
            # Pattern 3: Low battery → conservative movement (mostly forward)
            elif data['battery_level_t-1'][-1] < 30:
                direction_pattern = 0  # forward
            else:
                direction_pattern = np.random.choice([0, 1, 2, 3], p=[0.6, 0.15, 0.15, 0.1])
        else:
            direction_pattern = np.random.choice([0, 1, 2, 3])

        # Set current direction features (one-hot encoded)
        for j, dir_col in enumerate(direction_columns):
            data[dir_col].append(1 if j == direction_pattern else 0)

        # Obstacle detection logic
        if lidar_distance < 5:
            obstacle_prob = 0.8  # High probability of obstacle when close
        elif lidar_distance < 15:
            obstacle_prob = 0.4
        else:
            obstacle_prob = 0.1

        # Add some noise to obstacle detection
        obstacle_detected = 1 if np.random.random() < obstacle_prob else 0
        data['obstacle_detected_t-1'].append(obstacle_detected)

        # Future direction (target) - influenced by current state and obstacle
        if obstacle_detected:
            # If obstacle detected, avoid forward movement
            if direction_pattern == 0:  # currently going forward
                future_direction = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])  # turn left, right, or up
            else:
                # Continue current direction or make slight adjustments
                future_direction = direction_pattern
        else:
            # No obstacle, can continue or make normal adjustments
            if np.random.random() < 0.7:  # 70% chance to continue current direction
                future_direction = direction_pattern
            else:
                future_direction = np.random.choice([0, 1, 2, 3])

        # Set future direction targets (one-hot encoded)
        for j, dir_col in enumerate(direction_columns):
            data[f"{dir_col}_t-1"].append(1 if j == future_direction else 0)

    # Create DataFrame
    df = pd.DataFrame(data)

    # Add some missing values to simulate real data
    missing_mask = np.random.random(len(df)) < 0.02  # 2% missing values
    for col in all_feature_columns:
        df.loc[missing_mask, col] = np.nan

    # Fill missing values
    df = df.fillna(method='ffill').fillna(method='bfill')

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {len(all_feature_columns)}")
    print(f"Targets: {len(target_columns)}")

    # Print some statistics
    print("\nDataset Statistics:")
    print(f"Obstacle distribution: {df['obstacle_detected_t-1'].value_counts().to_dict()}")
    print(f"Direction distribution:")
    for dir_col in direction_columns:
        dir_count = df[dir_col].sum()
        print(f"  {dir_col}: {dir_count} ({dir_count / len(df) * 100:.1f}%)")

    return df


# Updated Data Preprocessing Function
def load_and_preprocess_with_directions(csv_path, seq_len=8):
    """
    Load and preprocess the enhanced UAV dataset with directions
    """
    df = pd.read_csv(csv_path)

    # Feature columns (current time step)
    feature_columns = [
        'imu_acc_x_t0', 'imu_acc_y_t0', 'imu_acc_z_t0',
        'imu_gyro_x_t0', 'imu_gyro_y_t0', 'imu_gyro_z_t0',
        'altitude_t-1', 'lidar_distance_t-1', 'speed_t-1',
        'wind_speed_t-1', 'battery_level_t-1',
        'direction_forward', 'direction_left', 'direction_right', 'direction_up'  # Current directions
    ]

    # Target columns (next time step predictions)
    target_columns = [
        'obstacle_detected_t-1',
        'direction_forward_t-1', 'direction_left_t-1', 'direction_right_t-1', 'direction_up_t-1'
    ]

    # Check for missing columns
    missing_cols = [col for col in feature_columns + target_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in dataset: {missing_cols}")

    # Fill NA values
    X = df[feature_columns].astype(float).fillna(method='ffill').fillna(df[feature_columns].mean())
    y_obstacle = df['obstacle_detected_t-1'].astype(int)
    y_directions = df[
        ['direction_forward_t-1', 'direction_left_t-1', 'direction_right_t-1', 'direction_up_t-1']].astype(int)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Build sequences
    states = []
    obstacle_targets = []
    direction_targets = []

    for i in range(seq_len, len(df)):
        seq = X_scaled[i - seq_len:i]
        states.append(seq.astype(np.float32))
        obstacle_targets.append(int(y_obstacle.iloc[i]))
        direction_targets.append(y_directions.iloc[i].values.astype(int))

    states = np.stack(states, axis=0)
    obstacle_targets = np.array(obstacle_targets, dtype=np.int64)
    direction_targets = np.array(direction_targets, dtype=np.int64)

    print(f"Preprocessed -> samples:{states.shape[0]} | seq_len:{seq_len} | features:{states.shape[2]}")
    print(f"Obstacle distribution: {np.bincount(obstacle_targets)}")

    direction_counts = np.sum(direction_targets, axis=0)
    direction_names = ['Forward', 'Left', 'Right', 'Up']
    print("Direction distribution:")
    for name, count in zip(direction_names, direction_counts):
        print(f"  {name}: {count} ({count / len(direction_targets) * 100:.1f}%)")

    return states, obstacle_targets, direction_targets, feature_columns, scaler


# Enhanced Reward Function for Direction Prediction
def compute_direction_reward(predicted_direction, true_direction, obstacle_detected):
    """
    Compute reward for direction prediction with obstacle awareness
    """
    base_reward = 0

    # Base reward for correct direction
    if predicted_direction == true_direction:
        base_reward += 1.5
    else:
        base_reward -= 0.8

    # Safety bonuses/penalties based on obstacle context
    if obstacle_detected:
        if predicted_direction == 0:  # Going forward toward obstacle
            base_reward -= 2.0  # Severe penalty
        elif predicted_direction in [1, 2, 3]:  # Turning away from obstacle
            base_reward += 1.0  # Safety bonus
    else:
        if predicted_direction == 0:  # Forward when no obstacle
            base_reward += 0.5  # Efficiency bonus

    # Energy efficiency consideration
    if predicted_direction == 3:  # Up direction uses more energy
        base_reward -= 0.3

    return base_reward


# Updated Combined Reward Function
def compute_enhanced_reward(obstacle_action, direction_action, true_obstacle, true_directions):
    """
    Combined reward for obstacle detection AND direction prediction
    """
    # Decode true direction from one-hot
    true_direction = np.argmax(true_directions)

    # Obstacle detection rewards
    if obstacle_action == true_obstacle == 1:
        obstacle_reward = 2.0  # correct detection
    elif obstacle_action == true_obstacle == 0:
        obstacle_reward = 1.0  # correct no obstacle
    elif obstacle_action == 1 and true_obstacle == 0:
        obstacle_reward = -1.5  # false alarm
    elif obstacle_action == 0 and true_obstacle == 1:
        obstacle_reward = -3.0  # miss is worse

    # Direction prediction reward (context-aware)
    direction_reward = compute_direction_reward(direction_action, true_direction, true_obstacle)

    # Combine with weights (obstacle detection is more critical)
    total_reward = obstacle_reward * 0.6 + direction_reward * 0.4

    # Bonus for optimal combined decision
    if obstacle_action == true_obstacle and direction_action == true_direction:
        if true_obstacle == 1 and direction_action != 0:  # Correctly avoiding obstacle
            total_reward += 2.0
        else:
            total_reward += 1.0

    return total_reward


# Example of how to use the dataset generation
if __name__ == "__main__":
    # Generate the dataset
    df = generate_complete_uav_dataset("uav_dataset_with_directions.csv")

    # Test loading and preprocessing
    try:
        states, obstacle_targets, direction_targets, feature_columns, scaler = load_and_preprocess_with_directions(
            "uav_dataset_with_directions.csv"
        )
        print("\nDataset successfully loaded and preprocessed!")
        print(f"Ready for training with {len(states)} sequences")
    except Exception as e:
        print(f"Error loading dataset: {e}")