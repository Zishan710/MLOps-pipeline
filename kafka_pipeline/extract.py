import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv('../.env')

# --- Database Connection ---
DB_USER     = 'mlops_user'
DB_PASSWORD = 'mlops_pass'
DB_HOST     = 'localhost'
DB_PORT     = '5432'
DB_NAME     = 'mlops_db'

connection_string = f'postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}'
engine = create_engine(connection_string)

# --- Output Path ---
output_path = '../data/raw/data.csv'
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# --- Extract Data ---
print("Connecting to PostgreSQL...")

with engine.connect() as conn:

    # Verify connection
    result = conn.execute(text("SELECT COUNT(*) FROM transactions"))
    count = result.scalar()
    print(f"Total records found in database: {count}")

    # Read full table into DataFrame
    print("Extracting data...")
    df = pd.read_sql(
        sql="SELECT * FROM transactions ORDER BY timestamp ASC",
        con=conn
    )

# --- Inspect Before Saving ---
print(f"\nDataFrame shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nData types:")
print(df.dtypes)

# --- Save to CSV ---
df.to_csv(output_path, index=False)
print(f"\nRaw dataset saved to: {output_path}")
print("Extraction complete.")