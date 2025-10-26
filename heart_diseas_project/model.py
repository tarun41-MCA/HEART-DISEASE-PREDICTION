# ============================
# train_models.py
# ============================

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# 1) Load dataset
df = pd.read_csv("cleaned_heart.csv")
df.drop_duplicates(inplace=True)

# Ensure target exists
assert "target" in df.columns, "Dataset must contain 'target' column (0/1)."

# Feature sets
basic_features = ["age", "sex", "cp", "fbs", "exang"]
all_features = [c for c in df.columns if c != "target"]

# BASIC MODEL (Logistic Regression)
X_basic = df[basic_features]
y = df["target"]

Xb_train, Xb_test, yb_train, yb_test = train_test_split(
    X_basic, y, test_size=0.3, random_state=42, stratify=y
)

basic_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])

basic_pipeline.fit(Xb_train, yb_train)
joblib.dump(basic_pipeline, "basic_heart_model.pkl")
print("✅ Saved: basic_heart_model.pkl")

# DETAILED MODEL (Random Forest)
X_all = df[all_features]
Xa_train, Xa_test, ya_train, ya_test = train_test_split(
    X_all, y, test_size=0.3, random_state=42, stratify=y
)

detailed_pipeline = Pipeline([
    ("scaler", StandardScaler()),  # RF doesn’t need scaling, but harmless
    ("clf", RandomForestClassifier(n_estimators=300, random_state=42))
])

detailed_pipeline.fit(Xa_train, ya_train)
joblib.dump(detailed_pipeline, "detailed_heart_model.pkl")
print("✅ Saved: detailed_heart_model.pkl")
