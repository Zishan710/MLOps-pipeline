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
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)
from xgboost import XGBClassifier
from dotenv import load_dotenv

# ================================================
# LOAD ENVIRONMENT VARIABLES
# ================================================
load_dotenv('../.env')

INPUT_PATH  = '../data/processed/features.csv'
MODEL_PATH  = '../fastapi/model.pkl'
MLFLOW_URI  = os.getenv('MLFLOW_URI',  'http://localhost:5000')
EXPERIMENT  = os.getenv('EXPERIMENT',  'transaction_status_prediction')

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

# ================================================
# MLFLOW SETUP
# ================================================
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT)

# ================================================
# LOAD DATA
# ================================================
print("=" * 60)
print("MLOps Training Pipeline")
print("=" * 60)
print("\nLoading processed features...")
df = pd.read_csv(INPUT_PATH)
print(f"Dataset shape : {df.shape}")

TARGET   = 'status'
FEATURES = [col for col in df.columns if col != TARGET]

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size    = 0.2,
    random_state = 42,
    stratify     = y
)

print(f"Train size    : {len(X_train)} rows")
print(f"Test size     : {len(X_test)} rows")
print(f"\nTarget distribution:")
print(y.value_counts().to_string())

# ================================================
# DEFINE MODELS
# ================================================
models = {
    'RandomForest': {
        'model': RandomForestClassifier(
            n_estimators = 100,
            max_depth    = 5,
            random_state = 42,
            class_weight = 'balanced'
        ),
        'params': {
            'n_estimators': 100,
            'max_depth'   : 5,
            'class_weight': 'balanced'
        }
    },
    'LogisticRegression': {
        'model': LogisticRegression(
            max_iter     = 1000,
            random_state = 42,
            class_weight = 'balanced'
        ),
        'params': {
            'max_iter'   : 1000,
            'class_weight': 'balanced'
        }
    },
    'XGBoost': {
        'model': XGBClassifier(
            n_estimators  = 100,
            max_depth     = 3,
            learning_rate = 0.1,
            random_state  = 42,
            eval_metric   = 'mlogloss',
            verbosity     = 0
        ),
        'params': {
            'n_estimators' : 100,
            'max_depth'    : 3,
            'learning_rate': 0.1,
            'eval_metric'  : 'mlogloss'
        }
    }
}

# ================================================
# TRAIN, EVALUATE, LOG ALL MODELS
# ================================================
results = {}

for model_name, model_config in models.items():

    print(f"\n{'=' * 60}")
    print(f"[TRAINING] {model_name}")
    print(f"{'=' * 60}")

    with mlflow.start_run(run_name=model_name):

        # --- Train ---
        model = model_config['model']
        model.fit(X_train, y_train)

        # --- Evaluate ---
        y_pred = model.predict(X_test)

        accuracy  = accuracy_score(y_test, y_pred)
        f1        = f1_score(       y_test, y_pred, average='weighted', zero_division=0)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall    = recall_score(   y_test, y_pred, average='weighted', zero_division=0)

        # --- Log Parameters ---
        mlflow.log_params(model_config['params'])

        # --- Log All Metrics ---
        mlflow.log_metric('accuracy',           accuracy)
        mlflow.log_metric('f1_weighted',        f1)
        mlflow.log_metric('precision_weighted', precision)
        mlflow.log_metric('recall_weighted',    recall)

        # --- Log Model to Registry ---
        if model_name == 'XGBoost':
            mlflow.xgboost.log_model(
                model,
                name                  = 'model',
                registered_model_name = f'mlops_{model_name}'
            )
        else:
            mlflow.sklearn.log_model(
                model,
                name                  = 'model',
                registered_model_name = f'mlops_{model_name}'
            )

        # --- Print Results ---
        print(f"\n  Accuracy            : {accuracy:.4f}  ({accuracy*100:.2f}%)")
        print(f"  F1 Score (weighted) : {f1:.4f}")
        print(f"  Precision (weighted): {precision:.4f}")
        print(f"  Recall (weighted)   : {recall:.4f}")

        label_map      = {0: 'failed', 1: 'pending', 2: 'success'}
        present_labels = sorted(y_test.unique())
        present_names  = [label_map[l] for l in present_labels]

        print(f"\n  Classification Report:")
        print(classification_report(
            y_test, y_pred,
            labels       = present_labels,
            target_names = present_names,
            zero_division = 0
        ))

        print(f"  Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        # --- Store for Comparison ---
        results[model_name] = {
            'model'    : model,
            'accuracy' : accuracy,
            'f1'       : f1,
            'precision': precision,
            'recall'   : recall
        }

# ================================================
# MODEL COMPARISON TABLE
# ================================================
print(f"\n{'=' * 60}")
print("MODEL COMPARISON")
print(f"{'=' * 60}")
print(f"{'Model':<25} {'F1':>8} {'Accuracy':>10} {'Precision':>11} {'Recall':>8}")
print(f"{'-' * 60}")

for name, m in results.items():
    print(f"{name:<25} {m['f1']:>8.4f} {m['accuracy']:>10.4f} {m['precision']:>11.4f} {m['recall']:>8.4f}")

# ================================================
# SELECT BEST MODEL
# Primary: F1, Tiebreak: Accuracy
# ================================================
best_name = max(
    results,
    key=lambda name: (results[name]['f1'], results[name]['accuracy'])
)

best = results[best_name]

print(f"\n{'=' * 60}")
print(f"BEST MODEL: {best_name}")
print(f"{'=' * 60}")
print(f"  F1 Score  : {best['f1']:.4f}")
print(f"  Accuracy  : {best['accuracy']:.4f}")
print(f"  Precision : {best['precision']:.4f}")
print(f"  Recall    : {best['recall']:.4f}")

# ================================================
# SAVE BEST MODEL AS PKL
# ================================================
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(best['model'], f)

print(f"\nBest model ({best_name}) saved to: {MODEL_PATH}")

# ================================================
# LOG BEST MODEL SELECTION TO MLFLOW
# ================================================
with mlflow.start_run(run_name='best_model_selection'):
    mlflow.log_param ('best_model',       best_name)
    mlflow.log_metric('best_f1',          best['f1'])
    mlflow.log_metric('best_accuracy',    best['accuracy'])
    mlflow.log_metric('best_precision',   best['precision'])
    mlflow.log_metric('best_recall',      best['recall'])

print("Best model selection logged to MLflow.")
print(f"\nTraining pipeline complete.")
print(f"MLflow UI → {MLFLOW_URI}")