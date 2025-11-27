import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os, time, math, threading, base64, requests
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import cv2
import csv
import mediapipe as mp

import yagmail

SENDER_EMAIL = "alokmis4270@gmail.com"
APP_PASSWORD = "rwvkxztfqskrikni" 
RECEIVER_EMAIL = "sumit291177@gmail.com"

MODEL_FILE = "fall_model.pkl"
DATA_FILE = "dataset.csv"
FALL_LOG_FILE = "fall_log.csv"
SNAPSHOT_DIR = "fall_snapshots"

if not os.path.exists(SNAPSHOT_DIR):
    os.makedirs(SNAPSHOT_DIR)

def send_email_alert(snapshot_path=None):
    body = "⚠️ Fall detected! Please check immediately."
    attachments = snapshot_path if snapshot_path else None
    try:
        yag = yagmail.SMTP(SENDER_EMAIL, APP_PASSWORD)
        yag.send(to=RECEIVER_EMAIL, subject="⚠️ Fall Detected!", contents=body, attachments=attachments)
        print(f"[EMAIL] Alert sent to {RECEIVER_EMAIL}")
    except Exception as e:
        print("[EMAIL ERROR]", e)

try:
    from playsound import playsound
    SOUND_AVAILABLE = True
except Exception:
    SOUND_AVAILABLE = False

def train_and_save_model():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"{DATA_FILE} not found.")
    print("Training model from", DATA_FILE)
    df = pd.read_csv(DATA_FILE)
    for col in ["Unnamed: 0", "Unnamed:0"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    expected_cols = {"ax", "ay", "az", "fall"}
    if not expected_cols.issubset(set(df.columns)):
        raise ValueError(f"Dataset must contain columns: {expected_cols}")
    X = df[["ax", "ay", "az"]].values
    y = df["fall"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print("Training complete. Test classification report:")
    print(classification_report(y_test, y_pred))
    joblib.dump(clf, MODEL_FILE)
    print("Saved model to", MODEL_FILE)
    return clf

def load_model_safe():
    if os.path.exists(MODEL_FILE):
        try:
            clf = joblib.load(MODEL_FILE)
            print("Loaded model from", MODEL_FILE)
            return clf
        except Exception as e:
            print("Failed to load model. Error:", e)
            try:
                os.remove(MODEL_FILE)
            except:
                pass
    return train_and_save_model()

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def compute_proxies_from_landmarks(lm_list, w, h, prev_mid_hip):
    left_sh = (lm_list[11].x * w, lm_list[11].y * h)
    right_sh = (lm_list[12].x * w, lm_list[12].y * h)
    left_hip = (lm_list[23].x * w, lm_list[23].y * h)
    right_hip = (lm_list[24].x * w, lm_list[24].y * h)
    mid_sh = ((left_sh[0] + right_sh[0]) / 2, (left_sh[1] + right_sh[1]) / 2)
    mid_hip = ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)

    dx = mid_sh[0] - mid_hip[0]
    dy = mid_sh[1] - mid_hip[1]
    angle = abs(math.degrees(math.atan2(dy, dx)))

    ys = [lm.y * h for lm in lm_list]
    box_h = max(ys) - min(ys)
    box_h_ratio = box_h / float(h)

    motion = 0.0
    if prev_mid_hip is not None:
        motion = math.hypot(mid_hip[0] - prev_mid_hip[0], mid_hip[1] - prev_mid_hip[1])

    ax = float(np.clip((motion / max(1.0, h / 6.0)) * 10.0, 0.0, 12.0))
    angle_from_vertical = abs(90.0 - angle)
    ay = float(np.clip((angle_from_vertical / 90.0) * 6.0, 0.0, 12.0))
    az = float(np.clip(box_h_ratio * 14.0, 0.0, 12.0))

    return (ax, ay, az, angle, box_h_ratio, motion, mid_hip)

# ---------------------- Fall logging ----------------------
def log_fall(ax, ay, az, proba):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    row = [timestamp, ax, ay, az, proba]
    write_header = not os.path.exists(FALL_LOG_FILE)
    with open(FALL_LOG_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "ax", "ay", "az", "probability"])
        writer.writerow(row)
    print(f"[LOG] Fall recorded at {timestamp}")

def save_fall_snapshot(frame):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(SNAPSHOT_DIR, f"fall_{timestamp}.jpg")
    cv2.imwrite(filename, frame)
    print(f"[SNAPSHOT] Saved fall image: {filename}")
    return filename

# ---------------------- Upload to dashboard ----------------------
def upload_to_dashboard(snapshot_path, ax, ay, az, probability):
    try:
        with open(snapshot_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        data = {
            "ax": ax,
            "ay": ay,
            "az": az,
            "probability": probability,
            "image": f"data:image/jpeg;base64,{img_b64}",
        }
        requests.post("http://127.0.0.1:5000/api/upload", json=data, timeout=3)
        print("[WEB] Sent fall data to dashboard")
    except Exception as e:
        print("[WEB ERROR]", e)

def main_loop():
    clf = load_model_safe()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    prev_mid_hip = None
    last_alert_time = 0
    alert_cooldown = 10  

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        print("Starting realtime detection. Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                ax, ay, az, angle, box_h_ratio, motion, mid_hip = compute_proxies_from_landmarks(lm, w, h, prev_mid_hip)
                prev_mid_hip = mid_hip

                feat = np.array([[ax, ay, az]])
                try:
                    pred = clf.predict(feat)[0]
                    proba = clf.predict_proba(feat)[0][1] if hasattr(clf, "predict_proba") else 0
                except Exception as e:
                    print("Model prediction error:", e)
                    pred, proba = 0, 0

                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                cv2.putText(frame, f"ax:{ax:.2f} ay:{ay:.2f} az:{az:.2f}", (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(frame, f"Pred:{pred} P:{round(proba, 2)}", (8, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if pred == 0 else (0, 0, 255), 2)

               
                if pred == 1 and (time.time() - last_alert_time) > alert_cooldown:
                    print("\n⚠️ FALL DETECTED! Features:", feat.tolist(), "Prob:", proba)
                    last_alert_time = time.time()

                    log_fall(ax, ay, az, proba)
                    snapshot_path = save_fall_snapshot(frame)
                    cv2.putText(frame, "⚠️ FALL DETECTED!", (w // 4, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                    if SOUND_AVAILABLE:
                        threading.Thread(target=lambda: playsound("alert.mp3"), daemon=True).start()

                    threading.Thread(target=send_email_alert, args=(snapshot_path,), daemon=True).start()
                    threading.Thread(target=upload_to_dashboard, args=(snapshot_path, ax, ay, az, proba), daemon=True).start()

            cv2.imshow("Fall Detection RF (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main_loop()
