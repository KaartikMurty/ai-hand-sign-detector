import os, pickle, joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from common import motion_features

clips = pickle.load(open("data/motion_clips.pkl", "rb"))
labels = np.array([c["language"] + ":" + c["label"] for c in clips])
print("Clips per class:", dict(zip(*np.unique(labels, return_counts=True))))

# Split by clip BEFORE augmenting, so the test score is honest.
tr, te = train_test_split(np.arange(len(clips)), test_size=0.25, stratify=labels, random_state=42)
rng = np.random.default_rng(0)


def variants(seq, n=8):
    """Original clip + random time-crops with a little noise (live window won't line up perfectly)."""
    out, L = [seq], len(seq)
    for _ in range(n):
        a = int(rng.integers(0, max(1, int(L * 0.2))))
        b = L - int(rng.integers(0, max(1, int(L * 0.2))))
        if b - a >= 8:
            crop = seq[a:b] + rng.normal(0, 0.003, seq[a:b].shape).astype(np.float32)
            out.append(crop)
    return out


X_tr, y_tr = [], []
for i in tr:
    for v in variants(clips[i]["seq"]):
        X_tr.append(motion_features(v)); y_tr.append(labels[i])
X_te = [motion_features(clips[i]["seq"]) for i in te]
y_te = labels[te]

model = ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(np.array(X_tr), np.array(y_tr))
print(classification_report(y_te, model.predict(np.array(X_te))))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/motion_model.joblib")
print("Saved models/motion_model.joblib")
