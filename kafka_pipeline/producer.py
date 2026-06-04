import json
import time
import uuid
import random
import numpy as np
from datetime import datetime, timedelta
from kafka import KafkaProducer

# --- Connect to Kafka ---
producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda x: json.dumps(x).encode('utf-8')
)

# --- Realistic Data Pools ---

# Weighted categories — groceries and food appear more often
categories = ['groceries', 'electronics', 'clothing', 'food', 'transport', 'healthcare']
category_weights = [0.30, 0.15, 0.20, 0.20, 0.10, 0.05]

# Weighted statuses — most transactions succeed
statuses = ['success', 'failed', 'pending']
status_weights = [0.85, 0.10, 0.05]

# Realistic amount ranges per category
amount_ranges = {
    'groceries':   (20.0,  500.0),
    'electronics': (500.0, 5000.0),
    'clothing':    (30.0,  300.0),
    'food':        (10.0,  100.0),
    'transport':   (5.0,   150.0),
    'healthcare':  (100.0, 3000.0)
}

# Fixed customer pool — same customers make multiple transactions
customer_pool = [
    {'name': 'Aarav Mehta',    'email': 'aarav.mehta@gmail.com'},
    {'name': 'Priya Sharma',   'email': 'priya.sharma@yahoo.com'},
    {'name': 'Rohan Patel',    'email': 'rohan.patel@outlook.com'},
    {'name': 'Sneha Verma',    'email': 'sneha.verma@gmail.com'},
    {'name': 'Karan Joshi',    'email': 'karan.joshi@hotmail.com'},
    {'name': 'Anjali Singh',   'email': 'anjali.singh@gmail.com'},
    {'name': 'Vikram Nair',    'email': 'vikram.nair@yahoo.com'},
    {'name': 'Neha Gupta',     'email': 'neha.gupta@outlook.com'},
    {'name': 'Arjun Desai',    'email': 'arjun.desai@gmail.com'},
    {'name': 'Pooja Iyer',     'email': 'pooja.iyer@hotmail.com'}
]

# --- Generate One Realistic Transaction ---
def generate_transaction():
    category = random.choices(categories, weights=category_weights, k=1)[0]
    status   = random.choices(statuses,    weights=status_weights,   k=1)[0]
    customer = random.choice(customer_pool)

    # Amount follows a log-normal distribution — most transactions small, few very large
    min_amt, max_amt = amount_ranges[category]
    amount = round(float(np.clip(np.random.lognormal(mean=3.5, sigma=1.0), min_amt, max_amt)), 2)

    # Timestamp spread across last 7 days — not all at the same moment
    random_seconds = random.randint(0, 7 * 24 * 60 * 60)
    timestamp = (datetime.now() - timedelta(seconds=random_seconds)).isoformat()

    return {
        'transaction_id':  str(uuid.uuid4()),
        'customer_name':   customer['name'],
        'customer_email':  customer['email'],
        'amount':          amount,
        'category':        category,
        'status':          status,
        'timestamp':       timestamp
    }

# --- Send Transactions to Kafka ---
print("Producer started. Sending transactions...")

for i in range(50):
    transaction = generate_transaction()
    producer.send('transactions', value=transaction)
    print(f"Sent [{i+1}/50]: {transaction['customer_name']:<20} | {transaction['category']:<12} | ${transaction['amount']:<10} | {transaction['status']}")
    time.sleep(0.5)

producer.flush()
producer.close()
print("\nAll 50 transactions sent successfully.")