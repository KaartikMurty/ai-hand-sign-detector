"""Record short motion clips for signs that move (J, Z).
Examples:
  python collect_motion.py --label J --clips 40
  python collect_motion.py --label Z --clips 40
  python collect_motion.py --label none --clips 60   # everything that is NOT J or Z
Controls: SPACE = start a clip (1 sec countdown, then it records), Q = quit
"""
import argparse, os, pickle, time
import cv2, numpy as np
from common import HandTracker, draw_hand, landmarks_to_array

ap = argparse.ArgumentParser()
ap.add_argument("--language", default="asl")
ap.add_argument("--label", required=True)
ap.add_argument("--clips", type=int, default=40)
ap.add_argument("--seconds", type=float, default=1.2)
args = ap.parse_args()

os.makedirs("data", exist_ok=True)
path = "data/motion_clips.pkl"
clips = pickle.load(open(path, "rb")) if os.path.exists(path) else []

cap = cv2.VideoCapture(0)
tracker = HandTracker()
READY = 1.0
state, t0, frames, saved, msg = "idle", 0.0, [], 0, ""

while cap.isOpened() and saved < args.clips:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    lm = tracker.process(frame)
    if lm:
        draw_hand(frame, lm)
    now = time.time()

    if state == "ready" and now - t0 >= READY:
        state, t0, frames = "rec", now, []
    elif state == "rec":
        if lm:
            frames.append(landmarks_to_array(lm))
        if now - t0 >= args.seconds:
            if len(frames) >= 10:
                clips.append({"language": args.language, "label": args.label, "seq": np.stack(frames)})
                with open(path, "wb") as f:
                    pickle.dump(clips, f)
                saved += 1
                msg = "saved"
            else:
                msg = "hand lost - clip discarded"
            state = "idle"

    color = {"idle": (0, 255, 0), "ready": (0, 200, 255), "rec": (0, 0, 255)}[state]
    title = {"idle": "SPACE = start clip", "ready": "GET READY...", "rec": "SIGN NOW"}[state]
    cv2.putText(frame, f"{args.language}:{args.label}  {saved}/{args.clips}  {msg}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, title, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    cv2.imshow("collect motion", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord(" ") and state == "idle":
        state, t0, msg = "ready", now, ""
    elif k == ord("q"):
        break

cap.release(); cv2.destroyAllWindows()
print(f"Saved {saved} clips for {args.language}:{args.label} (total clips: {len(clips)})")
