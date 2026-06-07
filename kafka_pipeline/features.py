import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# --- Paths ---
input_path  = '../data/validated/data.csv'
output_path = '../data/processed/features.csv'
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# --- Load Validated Data ---
print("Loading validated dataset...")
df = pd.read_csv(input_path)
print(f"Records loaded: {len(df)}")
print(f"Columns: {list(df.columns)}")
print("-" * 50)

# ================================================
# STEP 1 — Drop Irrelevant Columns
# ================================================
print("\n[STEP 1] Dropping irrelevant columns...")
drop_cols = ['id', 'transaction_id', 'customer_email']
df = df.drop(columns=drop_cols)
print(f"Dropped: {drop_cols}")
print(f"Remaining columns: {list(df.columns)}")

# ================================================
# STEP 2 — Extract Features from Timestamp
# ================================================
print("\n[STEP 2] Extracting time-based features from timestamp...")
df['timestamp'] = pd.to_datetime(df['timestamp'])

df['hour']        = df['timestamp'].dt.hour
df['day_of_week'] = df['timestamp'].dt.dayofweek   # 0=Monday, 6=Sunday
df['day_of_month']= df['timestamp'].dt.day
df['is_weekend']  = df['timestamp'].dt.dayofweek.isin([5, 6]).astype(int)

df = df.drop(columns=['timestamp'])
print("Created: hour, day_of_week, day_of_month, is_weekend")

# ================================================
# STEP 3 — Encode Categorical Columns
# ================================================
print("\n[STEP 3] Encoding categorical columns...")

# Label encode customer_name
le_customer = LabelEncoder()
df['customer_name'] = le_customer.fit_transform(df['customer_name'])
print(f"customer_name encoded — classes: {list(le_customer.classes_)}")

# One-hot encode category
df = pd.get_dummies(df, columns=['category'], prefix='cat', dtype=int)
print(f"category one-hot encoded — new columns: {[c for c in df.columns if c.startswith('cat_')]}")

# Label encode status
le_status = LabelEncoder()
df['status'] = le_status.fit_transform(df['status'])
print(f"status encoded — classes: {list(le_status.classes_)} → {list(range(len(le_status.classes_)))}")

# ================================================
# STEP 4 — Scale Numerical Columns
# ================================================
print("\n[STEP 4] Scaling numerical columns...")
scaler = MinMaxScaler()
scale_cols = ['amount', 'hour', 'day_of_week', 'day_of_month']
df[scale_cols] = scaler.fit_transform(df[scale_cols])
print(f"MinMaxScaler applied to: {scale_cols}")
print(f"All values now in range [0, 1]")

# ================================================
# STEP 5 — Create Derived Features
# ================================================
print("\n[STEP 5] Creating derived features...")

# High value transaction flag — top 25% amounts
amount_75th = df['amount'].quantile(0.75)
df['is_high_value'] = (df['amount'] >= amount_75th).astype(int)
print(f"is_high_value: 1 if amount >= 75th percentile ({amount_75th:.3f} scaled)")

# ================================================
# FINAL INSPECTION
# ================================================
print("\n" + "=" * 50)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 50)
print(f"Final shape     : {df.shape}")
print(f"Final columns   : {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nData types:")
print(df.dtypes)
print(f"\nStatistics:")
print(df.describe().round(3))

# --- Save Processed Dataset ---
df.to_csv(output_path, index=False)
print(f"\nProcessed dataset saved to: {output_path}")
print("Feature engineering complete.")