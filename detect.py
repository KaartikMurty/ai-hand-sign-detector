"""Live detection (letters + moving signs J/Z).
Example: python detect.py --language asl      (Q to quit)
"""
import argparse, os, time
from collections import deque, Counter
import cv2, joblib, numpy as np
from common import (HandTracker, draw_hand, extract_features, landmarks_to_array,
                    motion_features, motion_amount)

ap = argparse.ArgumentParser()
ap.add_argument("--language", default=None, help="limit predictions to one language, e.g. asl")
ap.add_argument("--threshold", type=float, default=0.7, help="confidence for static letters")
ap.add_argument("--motion-threshold", type=float, default=0.5, help="how much the hand must move before J/Z is checked")
ap.add_argument("--motion-confidence", type=float, default=0.75)
args = ap.parse_args()

prefix = (args.language + ":") if args.language else ""
model = joblib.load("models/sign_model.joblib")
classes = model.classes_
mask = np.array([c.startswith(prefix) for c in classes])

motion_model = None
if os.path.exists("models/motion_model.joblib"):
    motion_model = joblib.load("models/motion_model.joblib")
    mclasses = list(motion_model.classes_)
else:
    print("No motion model found - J/Z disabled (run collect_motion.py + train_motion.py)")

WINDOW = 1.2   # seconds of movement the motion model looks at
cap = cv2.VideoCapture(0)
tracker = HandTracker()
recent = deque(maxlen=8)
buf = deque()                      # (time, landmarks array)
hold_text, hold_until, cooldown_until = "", 0.0, 0.0

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    now = time.time()
    lm = tracker.process(frame)
    text = "no hand"

    if lm:
        draw_hand(frame, lm)
        arr = landmarks_to_array(lm)

        # --- moving signs (J, Z) ---
        buf.append((now, arr))
        while buf and now - buf[0][0] > WINDOW:
            buf.popleft()
        if motion_model is not None and now >= cooldown_until and len(buf) >= 10:
            seq = np.stack([a for _, a in buf])
            if motion_amount(seq) >= args.motion_threshold:
                probs = motion_model.predict_proba([motion_features(seq)])[0]
                j = probs.argmax()
                name = mclasses[j]
                if probs[j] >= args.motion_confidence and name.startswith(prefix) and not name.endswith(":none"):
                    hold_text = f"{name}  ({probs[j]:.0%}) [motion]"
                    hold_until = cooldown_until = now + 1.5
                    buf.clear()

        # --- static letters ---
        probs = model.predict_proba([extract_features(lm)])[0] * mask
        i = probs.argmax()
        recent.append(classes[i] if probs[i] >= args.threshold else "?")
        best, _ = Counter(recent).most_common(1)[0]
        text = best if best == "?" else f"{best}  ({probs[i]:.0%})"
    else:
        recent.clear(); buf.clear()

    if now < hold_until:
        text = hold_text
    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
    cv2.imshow("sign detector", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release(); cv2.destroyAllWindows()
