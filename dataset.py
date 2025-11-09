import numpy as np
import pandas as pd
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)


def generate_balanced_uav_dataset(num_samples=10000, output_file="balanced_uav_dataset.csv"):
    """
    Generate a balanced UAV navigation dataset with equal representation
    of all 5 actions based on contextual scenarios.
    """

    print(f"Generating balanced UAV dataset with {num_samples} samples...")

    data = []
    samples_per_action = num_samples // 5

    action_names = ['FORWARD', 'LEFT', 'RIGHT', 'UP', 'DOWN']

    for action_id in range(5):
        print(f"Generating {samples_per_action} samples for {action_names[action_id]}...")

        for _ in range(samples_per_action):
            if action_id == 0:  # FORWARD scenarios
                altitude = np.random.uniform(250, 450)  # Safe altitude
                lidar_distance = np.random.uniform(60, 100)  # Clear path
                obstacle_detected = 0
                speed = np.random.uniform(8, 15)
                wind_speed = np.random.uniform(0, 10)
                battery_level = np.random.uniform(40, 100)

            elif action_id == 1:  # LEFT scenarios
                altitude = np.random.uniform(200, 500)
                lidar_distance = np.random.uniform(10, 50)  # Obstacle ahead
                obstacle_detected = 1
                speed = np.random.uniform(5, 12)
                wind_speed = np.random.uniform(5, 20)  # Wind from right
                battery_level = np.random.uniform(30, 100)

            elif action_id == 2:  # RIGHT scenarios
                altitude = np.random.uniform(200, 500)
                lidar_distance = np.random.uniform(10, 50)  # Obstacle ahead
                obstacle_detected = 1
                speed = np.random.uniform(5, 12)
                wind_speed = np.random.uniform(5, 20)  # Wind from left
                battery_level = np.random.uniform(30, 100)

            elif action_id == 3:  # UP scenarios
                altitude = np.random.uniform(100, 250)  # Low altitude
                lidar_distance = np.random.uniform(10, 100)
                obstacle_detected = np.random.choice([0, 1], p=[0.3, 0.7])
                speed = np.random.uniform(3, 10)
                wind_speed = np.random.uniform(0, 15)
                battery_level = np.random.uniform(40, 100)

            else:  # DOWN scenarios (action_id == 4)
                altitude = np.random.uniform(450, 500)  # High altitude
                lidar_distance = np.random.uniform(40, 100)
                obstacle_detected = 0
                speed = np.random.uniform(3, 10)
                wind_speed = np.random.uniform(0, 10)
                battery_level = np.random.uniform(20, 60)  # Low battery favors DOWN

            # IMU data (acceleration and gyroscope)
            imu_acc_x = np.random.normal(0, 0.5)
            imu_acc_y = np.random.normal(0, 0.5)
            imu_acc_z = np.random.normal(9.81, 0.3)  # Gravity

            imu_gyro_x = np.random.normal(0, 0.2)
            imu_gyro_y = np.random.normal(0, 0.2)
            imu_gyro_z = np.random.normal(0, 0.2)

            # Add some noise to make it realistic
            altitude += np.random.normal(0, 5)
            lidar_distance += np.random.normal(0, 2)
            speed += np.random.normal(0, 0.5)

            # Clip values to valid ranges
            altitude = np.clip(altitude, 0, 500)
            lidar_distance = np.clip(lidar_distance, 0, 100)
            speed = np.clip(speed, 0, 20)
            wind_speed = np.clip(wind_speed, 0, 25)
            battery_level = np.clip(battery_level, 0, 100)

            data.append({
                'altitude': altitude,
                'lidar_distance': lidar_distance,
                'speed': speed,
                'wind_speed': wind_speed,
                'battery_level': battery_level,
                'obstacle_detected': obstacle_detected,
                'imu_acc_x': imu_acc_x,
                'imu_acc_y': imu_acc_y,
                'imu_acc_z': imu_acc_z,
                'imu_gyro_x': imu_gyro_x,
                'imu_gyro_y': imu_gyro_y,
                'imu_gyro_z': imu_gyro_z,
                'true_action': action_id
            })

    # Shuffle the dataset
    random.shuffle(data)

    # Create DataFrame
    df = pd.DataFrame(data)

    # Save to CSV
    df.to_csv(output_file, index=False)

    # Print statistics
    print(f"\n{'=' * 60}")
    print("Dataset Generation Complete!")
    print(f"{'=' * 60}")
    print(f"Total samples: {len(df)}")
    print(f"Saved to: {output_file}")

    print("\nAction Distribution:")
    action_counts = df['true_action'].value_counts().sort_index()
    for action_id, count in action_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {action_names[action_id]:<10}: {count:5d} ({percentage:5.1f}%)")

    print("\nFeature Statistics:")
    print(df.describe())

    return df


if __name__ == "__main__":
    # Generate dataset with 10,000 samples (2,000 per action)
    df = generate_balanced_uav_dataset(num_samples=10000, output_file="balanced_uav_dataset.csv")
    print("\n✅ Dataset ready for training!")