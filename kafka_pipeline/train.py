import os
import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --- Paths ---
input_path  = '../data/processed/features.csv'
model_path  = '../fastapi/model.pkl'
os.makedirs(os.path.dirname(model_path), exist_ok=True)

# --- Load Processed Features ---
print("Loading processed features...")
df = pd.read_csv(input_path)
print(f"Dataset shape: {df.shape}")
print("-" * 50)

# --- Define Features and Target ---
TARGET   = 'status'
FEATURES = [col for col in df.columns if col != TARGET]

X = df[FEATURES]
y = df[TARGET]

print(f"\nFeatures ({len(FEATURES)}): {FEATURES}")
print(f"Target: {TARGET}")
print(f"\nTarget distribution:")
print(y.value_counts())

# --- Train Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTrain size : {len(X_train)} rows")
print(f"Test size  : {len(X_test)} rows")

# --- Train Model ---
print("\n[TRAINING] Fitting Random Forest Classifier...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)
print("Training complete.")

# --- Evaluate Model ---
print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print(f"\nClassification Report:")
label_map = {0: 'failed', 1: 'pending', 2: 'success'}
present_labels = sorted(y_test.unique())
present_names  = [label_map[l] for l in present_labels]
print(classification_report(
    y_test, y_pred,
    labels=present_labels,
    target_names=present_names,
    zero_division=0
))

print(f"Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --- Feature Importance ---
print(f"\nTop 5 Most Important Features:")
importance_df = pd.DataFrame({
    'feature':   FEATURES,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(importance_df.head(5).to_string(index=False))

# --- Save Model ---
with open(model_path, 'wb') as f:
    pickle.dump(model, f)

print(f"\nModel saved to: {model_path}")
print("Training pipeline complete.")