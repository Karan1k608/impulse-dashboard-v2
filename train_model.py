import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Load dataset
df = pd.read_csv("synthetic_impulse_data.csv")

# One-hot encode category
df = pd.get_dummies(df, columns=["category"])

X = df.drop("impulse", axis=1)
y = df["impulse"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Lower threshold
y_prob = model.predict_proba(X_test)[:, 1]
threshold = 0.5
y_pred = (y_prob > threshold).astype(int)

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1_score": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
    "threshold_used": threshold
}

# Save model
with open("impulse_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save metrics
with open("metrics.pkl", "wb") as f:
    pickle.dump(metrics, f)

# Save feature importance
importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

importance_df.to_csv("feature_importance.csv", index=False)

print("Model trained successfully.")
print(metrics)