import streamlit as st
import pandas as pd
import numpy as np
import time
import pickle
import os
import math
import io
import random
from datetime import datetime

# -------------------------
# CONFIG
# -------------------------
CSV_FILE = "live_data.csv"
MODEL_FILE = "vehicle_health_model.pkl"
REFRESH_INTERVAL = 2         # seconds between screen updates
WINDOW_SIZE = 5              # smoothing window for model score
MAX_LIFE_HOURS = 100         # used for demonstrative RUL calculation

# -------------------------
# PAGE SETUP
# -------------------------
st.set_page_config(page_title="🚗 Vehicle PdM Dashboard (PKL)", layout="wide")
st.title("🚗 Smart Predictive Maintenance Dashboard (PKL)")
st.caption("Live monitoring (ESP8266 + DHT11 + MPU6050). Model: Python .pkl (deployable)")

# -------------------------
# THEME (dark/light)
# -------------------------
if "theme_choice" not in st.session_state:
    st.session_state.theme_choice = "Dark"

theme_choice = st.sidebar.radio("Theme", ["Dark", "Light"],
                                index=0 if st.session_state.theme_choice == "Dark" else 1)
st.session_state.theme_choice = theme_choice

if theme_choice == "Dark":
    bg_color, text_color = "#0e1117", "#ffffff"
else:
    bg_color, text_color = "#ffffff", "#000000"

st.markdown(f"""
    <style>
        [data-testid="stAppViewContainer"] {{ background-color: {bg_color}; color: {text_color}; }}
        .condition-box {{ text-align:center; font-size:56px; font-weight:800; padding:20px; border-radius:14px; color:white; margin-bottom:12px; }}
        .normal {{ background-color:#00b050; }}
        .warning {{ background-color:#ffc107; color:#111; }}
        .alert {{ background-color:#ff8000; }}
        .critical {{ background-color:#ff0000; }}
        .diag-box {{ padding:12px; border-radius:10px; background-color:#1e1e1e; color:#fff; margin-bottom:8px; border-left:6px solid #2196f3; }}
    </style>
""", unsafe_allow_html=True)

# -------------------------
# UTILS
# -------------------------
def safe_float(x):
    try:
        return float(x)
    except Exception:
        return math.nan

def parse_csv(filepath):
    """Read CSV robustly and return cleaned dataframe with parsed timestamp and numeric cols."""
    # read file with fallback
    try:
        df = pd.read_csv(filepath, header=0)
    except Exception:
        # try with flexible parsing
        with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
            txt = fh.read()
        df = pd.read_csv(io.StringIO(txt), header=0)

    # expected columns
    expected = ["timestamp","dht_temp","dht_hum","mpu_temp",
                "acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z"]
    if list(df.columns) != expected and df.shape[1] == len(expected):
        df.columns = expected

    # parse timestamp and numeric columns
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    for c in expected[1:]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan

    # compute vibration RMS (derived)
    df["vibration_rms"] = np.sqrt(df["acc_x"].fillna(0)**2 + df["acc_y"].fillna(0)**2 + df["acc_z"].fillna(0)**2)
    return df

def map_label_numeric_to_text(label):
    """Map numeric class (0..3) to human text used in training script mapping."""
    # In our training mapping:
    # 0 = critical, 1 = alert, 2 = warning, 3 = normal
    if label is None:
        return "❔ UNKNOWN"
    try:
        l = int(label)
    except Exception:
        return str(label)
    if l == 0:
        return "🔴 CRITICAL"
    if l == 1:
        return "🟠 ALERT"
    if l == 2:
        return "🟡 WARNING"
    if l == 3:
        return "🟢 NORMAL"
    return str(label)

def map_numeric_score_from_label(label):
    """Map numeric score for smoothing (0.5 .. 3.0)"""
    if label == 0: return 0.5
    if label == 1: return 1.5
    if label == 2: return 2.3
    if label == 3: return 3.0
    return 2.5

def diagnostic_messages_from_row(row):
    """Return list of diagnostic messages given last-row dict/Series."""
    msgs = []
    t = row.get("dht_temp", np.nan)
    h = row.get("dht_hum", np.nan)
    v = row.get("vibration_rms", np.nan)
    if not math.isnan(t):
        if t > 37:
            msgs.append(f"🌡 High temperature ({t:.1f} °C) — possible overheating or friction.")
        elif t > 33:
            msgs.append(f"🌡 Temperature rising ({t:.1f} °C) — monitor cooling.")
    if not math.isnan(h):
        if h > 90:
            msgs.append(f"💧 Very high humidity ({h:.1f}%) — risk of electrical malfunction.")
        elif h > 80:
            msgs.append(f"💧 Elevated humidity ({h:.1f}%) — check ventilation.")
    if not math.isnan(v):
        if v > 11:
            msgs.append(f"⚙ Excessive vibration ({v:.2f} g) — possible imbalance or loose mount.")
        elif v > 10:
            msgs.append(f"⚙ Vibration increasing ({v:.2f} g) — monitor for wear.")
    if not msgs:
        msgs.append("✅ All parameters within safe operating limits.")
    return msgs

# -------------------------
# LOAD MODEL (cached)
# -------------------------
@st.cache_resource
def load_model(path=MODEL_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, "rb") as f:
        payload = pickle.load(f)
    model = payload.get("model")
    features = payload.get("features")
    if model is None or features is None:
        # backward compatibility: if user stored differently
        model = payload if hasattr(payload, "predict") else model
        features = features or ["dht_temp","dht_hum","mpu_temp","acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z"]
    return model, features

try:
    model, feature_cols = load_model(MODEL_FILE)
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# -------------------------
# SESSION STATE
# -------------------------
if "pred_history" not in st.session_state:
    st.session_state.pred_history = []
if "downtime_seconds" not in st.session_state:
    st.session_state.downtime_seconds = 0.0
if "last_update" not in st.session_state:
    st.session_state.last_update = time.time()

# -------------------------
# Live container (single container -> no page blink)
# -------------------------
live = st.empty()

# Run a smooth loop that updates only the container
while True:
    with live.container():
        # Read CSV
        if not os.path.exists(CSV_FILE):
            st.warning(f"CSV file '{CSV_FILE}' not found. Start your logger (mpu_dht_logger.py).")
            time.sleep(REFRESH_INTERVAL)
            continue

        try:
            df = parse_csv(CSV_FILE)
        except Exception as e:
            st.warning(f"Could not read CSV yet: {e}")
            time.sleep(REFRESH_INTERVAL)
            continue

        if df.empty:
            st.info("Waiting for live sensor data...")
            time.sleep(REFRESH_INTERVAL)
            continue

        # Work with the recent window
        df = df.tail(60).reset_index(drop=True)

        # Prepare input for model (last row)
        last_row = df.tail(1)
        X_input = last_row[feature_cols].fillna(0)
        # If model expects 2D list
        try:
            pred_label = model.predict(X_input)[0]
            # also get probabilities if available
            pred_proba = None
            if hasattr(model, "predict_proba"):
                pred_proba = model.predict_proba(X_input)[0]
        except Exception as e:
            st.error(f"Model prediction error: {e}")
            time.sleep(REFRESH_INTERVAL)
            continue

        # Map to text & numeric score and smooth
        label_text = map_label_numeric_to_text(pred_label)
        label_score = map_numeric_score_from_label(int(pred_label)) if isinstance(pred_label, (int, float)) else 2.5

        st.session_state.pred_history.append(label_score)
        if len(st.session_state.pred_history) > WINDOW_SIZE:
            st.session_state.pred_history.pop(0)
        avg_score = float(np.mean(st.session_state.pred_history))

        # Decide final condition using smoothed score
        if avg_score < 1.0:
            final_text, final_class = "🔴 CRITICAL", "critical"
        elif avg_score < 1.8:
            final_text, final_class = "🟠 ALERT", "alert"
        elif avg_score < 2.4:
            final_text, final_class = "🟡 WARNING", "warning"
        else:
            final_text, final_class = "🟢 NORMAL", "normal"

        # Update downtime if not normal
        now_ts = time.time()
        elapsed = now_ts - st.session_state.last_update
        st.session_state.last_update = now_ts
        if final_class in ["warning", "alert", "critical"]:
            st.session_state.downtime_seconds += elapsed

        # Diagnostic messages:
        last_vals = last_row.iloc[0].to_dict()
        diag_msgs = diagnostic_messages_from_row(last_vals)

        # UI: condition box
        st.markdown(f'<div class="condition-box {final_class}">{final_text}</div>', unsafe_allow_html=True)

        # show diagnostic boxes only when condition not normal
        if final_class != "normal":
            for m in diag_msgs:
                st.markdown(f'<div class="diag-box">{m}</div>', unsafe_allow_html=True)

        # Top metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Temperature (°C)", f"{last_vals.get('dht_temp', float('nan')):.1f}")
        m2.metric("Humidity (%)", f"{last_vals.get('dht_hum', float('nan')):.1f}")
        m3.metric("Vibration (RMS g)", f"{last_vals.get('vibration_rms', float('nan')):.3f}")

        # Charts
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Temperature & Humidity")
            ph = df.set_index("timestamp")[["dht_temp", "dht_hum"]]
            st.line_chart(ph)
        with c2:
            st.subheader("Vibration (RMS g)")
            pv = df.set_index("timestamp")[["vibration_rms"]]
            st.line_chart(pv)

        st.subheader("Gyroscope (x,y,z)")
        st.line_chart(df.set_index("timestamp")[["gyro_x", "gyro_y", "gyro_z"]])

        # Bottom metrics
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Smoothed Score", f"{avg_score:.2f} / 3.00")
        b2.metric("RUL (hrs est.)", f"{(avg_score/3.0*MAX_LIFE_HOURS):.1f}")
        b3.metric("Downtime (s)", f"{st.session_state.downtime_seconds:.1f}")
        b4.metric("Samples", f"{len(df)}")

        st.caption(f"Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Model label: {pred_label}")

        # Export report (unique key to avoid duplicate key issues)
        export_key = f"exp_{int(time.time())}_{random.randint(0,9999)}"
        if st.button("📄 Export Detailed Report", key=export_key):
            fname = f"service_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(fname, "w", encoding="utf-8") as fh:
                fh.write("SMART VEHICLE PREDICTIVE MAINTENANCE REPORT\n")
                fh.write("===========================================\n")
                fh.write(f"Generated: {datetime.now()}\n\n")
                fh.write(f"Overall Condition: {final_text}\n")
                fh.write(f"Model label: {pred_label}\n")
                if pred_proba is not None:
                    fh.write("Model probabilities: " + ", ".join([f"{p:.3f}" for p in pred_proba]) + "\n")
                fh.write("\nLatest Sensor Snapshot:\n")
                fh.write(f" Timestamp: {last_vals.get('timestamp')}\n")
                fh.write(f" Temperature (°C): {last_vals.get('dht_temp')}\n")
                fh.write(f" Humidity (%): {last_vals.get('dht_hum')}\n")
                fh.write(f" Vibration RMS (g): {last_vals.get('vibration_rms'):.3f}\n")
                fh.write(f" Gyro (x,y,z): {last_vals.get('gyro_x')}, {last_vals.get('gyro_y')}, {last_vals.get('gyro_z')}\n\n")
                fh.write("Diagnostics:\n")
                for m in diag_msgs:
                    fh.write(f" - {m}\n")
                fh.write("\nRecommendations:\n")
                if final_class == "critical":
                    fh.write(" Immediate shutdown & service recommended.\n")
                elif final_class == "alert":
                    fh.write(" Schedule maintenance within few hours.\n")
                elif final_class == "warning":
                    fh.write(" Monitor and plan inspection.\n")
                else:
                    fh.write(" All normal — routine monitoring.\n")
            with open(fname, "rb") as fh:
                st.download_button("⬇️ Download Report", fh, file_name=fname, mime="text/plain")

    # Sleep outside container (no page reload -> no blink)
    time.sleep(REFRESH_INTERVAL)
