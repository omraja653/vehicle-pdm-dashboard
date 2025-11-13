import serial
import csv
import time
from datetime import datetime

# --- CONFIG ---
PORT = "COM8"     # <-- Change this if your ESP8266 uses another COM port
BAUD = 115200
CSV_FILE = "live_data.csv"   # <-- UPDATED: new CSV file name for dashboard

# --- SETUP SERIAL CONNECTION ---
try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)
    ser.reset_input_buffer()
    print(f"✅ Connected to ESP8266 on {PORT} at {BAUD} baud.\n")
except Exception as e:
    print(f"❌ Could not open port {PORT}: {e}")
    exit()

print("Logging sensor data... (Press Ctrl+C to stop)\n")

# --- Create CSV file with header ---
with open(CSV_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "timestamp",
        "dht_temp", "dht_hum", "mpu_temp",
        "acc_x", "acc_y", "acc_z",
        "gyro_x", "gyro_y", "gyro_z"
    ])

# --- Read and log data continuously ---
try:
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line and not line.startswith("timestamp"):  # skip header lines
                values = line.split(",")
                if len(values) == 10:
                    # add current system timestamp
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    writer.writerow([timestamp] + values[1:])  # skip sensor's own timestamp if present
                    f.flush()
                    print([timestamp] + values[1:])
except KeyboardInterrupt:
    print("\n🛑 Logging stopped by user.")
    ser.close()
    print(f"✅ Data saved to {CSV_FILE}")
