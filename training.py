import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle

# ============================
# 1. LOAD DATASET
# ============================
DATASET = "enhanced_balanced_sensor_dataset.csv"   # your dataset file

df = pd.read_csv(DATASET)

# If timestamp exists, drop it
if "timestamp" in df.columns:
    df = df.drop(columns=["timestamp"])

# ============================
# 2. CREATE CONDITION LABELS
# ============================

def classify_row(row):
    temp = row['dht_temp']
    hum = row['dht_hum']
    vib = np.sqrt(row['acc_x']**2 + row['acc_y']**2 + row['acc_z']**2)

    # ----- CRITICAL -----
    if temp > 45 or vib > 12 or hum > 95:
        return 0
    # ----- ALERT -----
    if temp > 40 or vib > 11 or hum > 90:
        return 1
    # ----- WARNING -----
    if temp > 35 or vib > 10 or hum > 80:
        return 2
    # ----- NORMAL -----
    return 3

df['condition_class'] = df.apply(classify_row, axis=1)

print("Label distribution:")
print(df['condition_class'].value_counts())

# ============================
# 3. FEATURES & LABEL
# ============================

FEATURES = [
    "dht_temp", "dht_hum", "mpu_temp",
    "acc_x", "acc_y", "acc_z",
    "gyro_x", "gyro_y", "gyro_z"
]

X = df[FEATURES]
y = df['condition_class']

# ============================
# 4. TRAIN-TEST SPLIT
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ============================
# 5. TRAIN MODEL
# ============================

model = GradientBoostingClassifier(
    n_estimators=400,
    learning_rate=0.04,
    max_depth=3,
    subsample=0.9
)

model.fit(X_train, y_train)

# ============================
# 6. EVALUATE MODEL
# ============================

pred = model.predict(X_test)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n")
print(classification_report(y_test, pred))

# ============================
# 7. SAVE MODEL AS PKL
# ============================

save_obj = {
    "model": model,
    "features": FEATURES
}

with open("vehicle_health_model.pkl", "wb") as f:
    pickle.dump(save_obj, f)

print("\n🎉 Model saved as vehicle_health_model.pkl")
