import os
import pandas as pd
from datetime import datetime

# --- Paths ---
input_path  = '../data/raw/data.csv'
output_path = '../data/validated/data.csv'
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# --- Valid Value Sets ---
VALID_CATEGORIES = {'groceries', 'electronics', 'clothing', 'food', 'transport', 'healthcare'}
VALID_STATUSES   = {'success', 'failed', 'pending'}

# --- Load Raw Data ---
print("Loading raw dataset...")
df = pd.read_csv(input_path)
initial_count = len(df)
print(f"Records loaded: {initial_count}")
print("-" * 50)

# ================================================
# CHECK 1 — Missing Values
# ================================================
print("\n[CHECK 1] Missing Values")
missing = df.isnull().sum()
missing_cols = missing[missing > 0]

if missing_cols.empty:
    print("PASSED — No missing values found.")
else:
    print(f"FAILED — Missing values detected:")
    print(missing_cols)
    print("Dropping rows with missing values...")
    df = df.dropna()
    print(f"Records remaining: {len(df)}")

# ================================================
# CHECK 2 — Duplicate Records
# ================================================
print("\n[CHECK 2] Duplicate Records")
duplicate_count = df.duplicated(subset=['transaction_id']).sum()

if duplicate_count == 0:
    print("PASSED — No duplicate transaction IDs found.")
else:
    print(f"FAILED — {duplicate_count} duplicate(s) detected.")
    print("Removing duplicates, keeping first occurrence...")
    df = df.drop_duplicates(subset=['transaction_id'], keep='first')
    print(f"Records remaining: {len(df)}")

# ================================================
# CHECK 3 — Data Types
# ================================================
print("\n[CHECK 3] Data Types")
type_errors = []

# amount must be numeric
if not pd.api.types.is_numeric_dtype(df['amount']):
    type_errors.append("amount is not numeric")
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce')

# timestamp must be parseable as datetime
try:
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    print("PASSED — timestamp parsed as datetime successfully.")
except Exception:
    type_errors.append("timestamp could not be parsed as datetime")

if not type_errors:
    print("PASSED — All columns have correct data types.")
else:
    print(f"FIXED — Type issues corrected: {type_errors}")

# ================================================
# CHECK 4 — Invalid Values
# ================================================
print("\n[CHECK 4] Invalid Values")
invalid_issues = []

# Amount must be positive
negative_amounts = df[df['amount'] <= 0]
if not negative_amounts.empty:
    invalid_issues.append(f"{len(negative_amounts)} negative or zero amounts")
    df = df[df['amount'] > 0]

# Amount must be within realistic range
extreme_amounts = df[df['amount'] > 10000]
if not extreme_amounts.empty:
    invalid_issues.append(f"{len(extreme_amounts)} amounts above 10000")
    df = df[df['amount'] <= 10000]

# Category must be from valid set
invalid_categories = df[~df['category'].isin(VALID_CATEGORIES)]
if not invalid_categories.empty:
    invalid_issues.append(f"{len(invalid_categories)} invalid categories")
    df = df[df['category'].isin(VALID_CATEGORIES)]

# Status must be from valid set
invalid_statuses = df[~df['status'].isin(VALID_STATUSES)]
if not invalid_statuses.empty:
    invalid_issues.append(f"{len(invalid_statuses)} invalid statuses")
    df = df[df['status'].isin(VALID_STATUSES)]

# Timestamp must not be in the future
df['timestamp'] = pd.to_datetime(df['timestamp'])
future_timestamps = df[df['timestamp'] > datetime.now()]
if not future_timestamps.empty:
    invalid_issues.append(f"{len(future_timestamps)} future timestamps")
    df = df[df['timestamp'] <= datetime.now()]

if len(invalid_issues) == 0:
    print("PASSED — No invalid values found.")
else:
    print(f"FIXED — Invalid value issues corrected: {invalid_issues}")

# ================================================
# VALIDATION SUMMARY
# ================================================
final_count = len(df)
removed     = initial_count - final_count

print("\n" + "=" * 50)
print("VALIDATION SUMMARY")
print("=" * 50)
print(f"Records before validation : {initial_count}")
print(f"Records after  validation : {final_count}")
print(f"Records removed           : {removed}")
print(f"\nCategory distribution:")
print(df['category'].value_counts())
print(f"\nStatus distribution:")
print(df['status'].value_counts())
print(f"\nAmount statistics:")
print(df['amount'].describe().round(2))

# --- Save Validated Dataset ---
df.to_csv(output_path, index=False)
print(f"\nValidated dataset saved to: {output_path}")
print("Validation complete.")