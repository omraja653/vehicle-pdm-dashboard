import pandas as pd
import numpy as np
import time
from datetime import datetime

# === CONFIGURATION ===
CSV_FILE = "live_data.csv"
UPDATE_INTERVAL = 1.0          # seconds between new samples
ROWS_TO_KEEP = 200             # keep last 200 rows in CSV
PHASE_DURATION = 20            # seconds per condition phase

# === BASELINE VALUES FOR SMOOTH TRANSITION ===
state_profiles = {
    "normal": {
        "dht_temp": (26, 1),
        "dht_hum": (55, 3),
        "mpu_temp": (26, 1),
        "acc_x": (0.3, 0.1),
        "acc_y": (0.2, 0.1),
        "acc_z": (8.7, 0.2),
        "gyro_x": (0.05, 0.02),
        "gyro_y": (0.04, 0.02),
        "gyro_z": (0.03, 0.02)
    },
    "warning": {
        "dht_temp": (33.5, 1),
        "dht_hum": (72, 4),
        "mpu_temp": (34, 1),
        "acc_x": (0.6, 0.1),
        "acc_y": (0.4, 0.1),
        "acc_z": (9.3, 0.3),
        "gyro_x": (0.15, 0.04),
        "gyro_y": (0.14, 0.04),
        "gyro_z": (0.15, 0.04)
    },
    "alert": {
        "dht_temp": (39, 1.5),
        "dht_hum": (85, 4),
        "mpu_temp": (40, 1.5),
        "acc_x": (1.1, 0.2),
        "acc_y": (0.9, 0.2),
        "acc_z": (10.8, 0.3),
        "gyro_x": (0.35, 0.05),
        "gyro_y": (0.40, 0.05),
        "gyro_z": (0.42, 0.05)
    },
    "critical": {
        "dht_temp": (46, 1.8),
        "dht_hum": (92, 5),
        "mpu_temp": (48, 1.5),
        "acc_x": (1.8, 0.2),
        "acc_y": (1.7, 0.2),
        "acc_z": (12.4, 0.3),
        "gyro_x": (0.90, 0.2),
        "gyro_y": (0.95, 0.2),
        "gyro_z": (1.0, 0.2)
    }
}

STATE_ORDER = ["normal", "warning", "alert", "critical"]


def generate_sample(state_name):
    """Generate one sensor reading for a given state."""
    profile = state_profiles[state_name]
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dht_temp": np.random.normal(*profile["dht_temp"]),
        "dht_hum": np.random.normal(*profile["dht_hum"]),
        "mpu_temp": np.random.normal(*profile["mpu_temp"]),
        "acc_x": np.random.normal(*profile["acc_x"]),
        "acc_y": np.random.normal(*profile["acc_y"]),
        "acc_z": np.random.normal(*profile["acc_z"]),
        "gyro_x": np.random.normal(*profile["gyro_x"]),
        "gyro_y": np.random.normal(*profile["gyro_y"]),
        "gyro_z": np.random.normal(*profile["gyro_z"]),
    }


# === MAIN LOOP ===
print("🚀 Starting Multi-Condition Vehicle Health Simulator...")
print("This will continuously cycle through: NORMAL → WARNING → ALERT → CRITICAL\n")
print("Press Ctrl + C to stop.\n")

state_index = 0
state_start_time = time.time()

while True:
    try:
        current_state = STATE_ORDER[state_index]

        # Time-based state switching
        if time.time() - state_start_time >= PHASE_DURATION:
            state_index = (state_index + 1) % len(STATE_ORDER)
            state_start_time = time.time()
            current_state = STATE_ORDER[state_index]
            print(f"\n➡️ Switching to next state: **{current_state.upper()}**\n")

        # Generate simulated sample
        sample = generate_sample(current_state)

        # Read existing CSV
        try:
            df = pd.read_csv(CSV_FILE)
        except FileNotFoundError:
            df = pd.DataFrame(columns=[
                "timestamp","dht_temp","dht_hum","mpu_temp",
                "acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z"
            ])

        # Append new sample and keep last rows
        df = pd.concat([df, pd.DataFrame([sample])], ignore_index=True).tail(ROWS_TO_KEEP)

        # Save updated CSV
        df.to_csv(CSV_FILE, index=False)

        print(f"[{sample['timestamp']}] {current_state.upper():8} | "
              f"T={sample['dht_temp']:.1f}°C | H={sample['dht_hum']:.1f}% | RMS-Z={sample['acc_z']:.2f}")

        time.sleep(UPDATE_INTERVAL)

    except KeyboardInterrupt:
        print("\n🛑 Simulator stopped by user.")
        break

    except Exception as e:
        print(f"⚠️ ERROR: {e}")
        time.sleep(2)
