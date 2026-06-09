import os
import pickle
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from xgboost import XGBClassifier

# ================================================
# CONFIGURATION
# ================================================
INPUT_PATH  = '../data/processed/features.csv'
MODEL_PATH  = '../fastapi/model.pkl'
MLFLOW_URI  = 'http://localhost:5000'
EXPERIMENT  = 'transaction_status_prediction'

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

# ================================================
# MLFLOW SETUP
# ================================================
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT)

# ================================================
# LOAD DATA
# ================================================
print("Loading processed features...")
df = pd.read_csv(INPUT_PATH)
print(f"Dataset shape: {df.shape}")
print("-" * 60)

TARGET   = 'status'
FEATURES = [col for col in df.columns if col != TARGET]

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Train size : {len(X_train)} rows")
print(f"Test size  : {len(X_test)} rows")
print(f"Target distribution:\n{y.value_counts()}")

# ================================================
# DEFINE MODELS
# ================================================
models = {
    'RandomForest': {
        'model': RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42,
            class_weight='balanced'
        ),
        'params': {
            'n_estimators': 100,
            'max_depth': 5,
            'class_weight': 'balanced'
        }
    },
    'LogisticRegression': {
        'model': LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced'
        ),
        'params': {
            'max_iter': 1000,
            'class_weight': 'balanced'
        }
    },
    'XGBoost': {
        'model': XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
            eval_metric='mlogloss',
            verbosity=0
        ),
        'params': {
            'n_estimators': 100,
            'max_depth': 3,
            'learning_rate': 0.1,
            'eval_metric': 'mlogloss'
        }
    }
}

# ================================================
# TRAIN, EVALUATE, LOG ALL MODELS
# ================================================
results = {}

for model_name, model_config in models.items():

    print(f"\n[TRAINING] {model_name}...")

    with mlflow.start_run(run_name=model_name):

        # --- Train ---
        model = model_config['model']
        model.fit(X_train, y_train)

        # --- Evaluate ---
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        f1       = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        # --- Log Parameters to MLflow ---
        mlflow.log_params(model_config['params'])

        # --- Log Metrics to MLflow ---
        mlflow.log_metric('accuracy', accuracy)
        mlflow.log_metric('f1_weighted', f1)

        # --- Log Model to MLflow Registry ---
        if model_name == 'XGBoost':
            mlflow.xgboost.log_model(
                model,
                name='model',
                registered_model_name=f'mlops_{model_name}'
            )
        else:
            mlflow.sklearn.log_model(
                model,
                name='model',
                registered_model_name=f'mlops_{model_name}'
            )

        # --- Print Results ---
        print(f"  Accuracy    : {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  F1 Weighted : {f1:.4f}")

        label_map      = {0: 'failed', 1: 'pending', 2: 'success'}
        present_labels = sorted(y_test.unique())
        present_names  = [label_map[l] for l in present_labels]

        print(f"\n  Classification Report:")
        print(classification_report(
            y_test, y_pred,
            labels=present_labels,
            target_names=present_names,
            zero_division=0
        ))

        print(f"  Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        # --- Store Results for Comparison ---
        results[model_name] = {
            'model'   : model,
            'accuracy': accuracy,
            'f1'      : f1
        }

# ================================================
# SELECT BEST MODEL
# ================================================
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(f"{'Model':<25} {'F1 Weighted':<15} {'Accuracy':<10}")
print("-" * 60)

for name, metrics in results.items():
    print(f"{name:<25} {metrics['f1']:<15.4f} {metrics['accuracy']:<10.4f}")

# Primary: highest F1 — tiebreak: highest Accuracy
best_name = max(
    results,
    key=lambda name: (results[name]['f1'], results[name]['accuracy'])
)

best_model   = results[best_name]['model']
best_f1      = results[best_name]['f1']
best_accuracy= results[best_name]['accuracy']

print(f"\nBest Model : {best_name}")
print(f"Best F1    : {best_f1:.4f}")
print(f"Best Acc   : {best_accuracy:.4f}")

# ================================================
# SAVE BEST MODEL AS PKL
# ================================================
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(best_model, f)

print(f"\nBest model ({best_name}) saved to: {MODEL_PATH}")

# ================================================
# LOG BEST MODEL INFO TO MLFLOW
# ================================================
with mlflow.start_run(run_name='best_model_selection'):
    mlflow.log_param('best_model', best_name)
    mlflow.log_metric('best_f1', best_f1)
    mlflow.log_metric('best_accuracy', best_accuracy)

print("\nBest model selection logged to MLflow.")
print("Training pipeline complete.")
print(f"\nMLflow UI → http://localhost:5000")