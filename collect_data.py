"""Record training samples for one sign.
Example: python collect_data.py --language asl --label A --samples 300
Controls: SPACE = start recording, Q = quit
"""
import argparse, csv, os
import cv2
from common import HandTracker, draw_hand, extract_features

ap = argparse.ArgumentParser()
ap.add_argument("--language", default="asl")
ap.add_argument("--label", required=True)
ap.add_argument("--samples", type=int, default=300)
args = ap.parse_args()

os.makedirs("data", exist_ok=True)
path = "data/dataset.csv"
new_file = not os.path.exists(path)
f = open(path, "a", newline="")
writer = csv.writer(f)
if new_file:
    writer.writerow(["language", "label"] + [f"f{i}" for i in range(63)])

cap = cv2.VideoCapture(0)
tracker = HandTracker()
recording, count = False, 0

while cap.isOpened() and count < args.samples:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)  # mirror view; keep same in detect.py
    lm = tracker.process(frame)
    if lm:
        draw_hand(frame, lm)
        if recording:
            writer.writerow([args.language, args.label] + extract_features(lm).tolist())
            count += 1
    status = f"{args.language}:{args.label}  {count}/{args.samples}  " + ("REC" if recording else "press SPACE")
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("collect", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord(" "):
        recording = True
    elif k == ord("q"):
        break

f.close(); cap.release(); cv2.destroyAllWindows()
print(f"Saved {count} samples for {args.language}:{args.label}")
