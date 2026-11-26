import os, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

df = pd.read_csv("data/dataset.csv")
X = df[[f"f{i}" for i in range(63)]].values
y = (df["language"] + ":" + df["label"].astype(str)).values   # e.g. "asl:A"

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42),
)
model.fit(X_tr, y_tr)
print(classification_report(y_te, model.predict(X_te)))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/sign_model.joblib")
print("Saved models/sign_model.joblib")
