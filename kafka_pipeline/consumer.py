import json
import psycopg2
from kafka import KafkaConsumer
from dotenv import load_dotenv
import os

load_dotenv('../.env')

# --- Connect to PostgreSQL ---
conn = psycopg2.connect(
    host='localhost',
    port=5432,
    database='mlops_db',
    user='mlops_user',
    password='mlops_pass'
)
cursor = conn.cursor()

# --- Create Table If Not Exists ---
cursor.execute('''
    CREATE TABLE IF NOT EXISTS transactions (
        id SERIAL PRIMARY KEY,
        transaction_id VARCHAR(100) UNIQUE,
        customer_name VARCHAR(100),
        customer_email VARCHAR(100),
        amount FLOAT,
        category VARCHAR(50),
        status VARCHAR(50),
        timestamp TIMESTAMP
    )
''')
conn.commit()
print("Table ready.")

# --- Connect to Kafka ---
consumer = KafkaConsumer(
    'transactions',
    bootstrap_servers='localhost:9092',
    auto_offset_reset='earliest',
    enable_auto_commit=True,
    group_id='transaction-consumer-group',
    value_deserializer=lambda x: json.loads(x.decode('utf-8'))
)

print("Consumer started. Waiting for messages...")

# --- Read and Store Messages ---
message_count = 0

for message in consumer:
    data = message.value

    try:
        cursor.execute('''
            INSERT INTO transactions 
                (transaction_id, customer_name, customer_email, amount, category, status, timestamp)
            VALUES 
                (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (transaction_id) DO NOTHING
        ''', (
            data['transaction_id'],
            data['customer_name'],
            data['customer_email'],
            data['amount'],
            data['category'],
            data['status'],
            data['timestamp']
        ))
        conn.commit()
        message_count += 1
        print(f"Stored [{message_count}]: {data['transaction_id']} | {data['category']} | ${data['amount']}")

    except Exception as e:
        print(f"Error inserting record: {e}")
        conn.rollback()

    if message_count >= 50:
        print("All 50 messages consumed and stored.")
        break

cursor.close()
conn.close()
consumer.close()
print("Consumer closed.")