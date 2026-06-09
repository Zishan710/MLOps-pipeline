# MLOps Pipeline — Transaction Status Prediction

An end-to-end MLOps pipeline for transaction status prediction using
Kafka, PostgreSQL, DVC, MLflow, and FastAPI.

---

## Architecture

```
Kafka Producer → Kafka Topic → Kafka Consumer → PostgreSQL
                                                     ↓
                                              Data Extraction
                                                     ↓
                                           Data Validation (4 checks)
                                                     ↓
                                          Feature Engineering
                                                     ↓
                                     Model Training (3 models)
                                     RandomForest | XGBoost | LogisticRegression
                                                     ↓
                                        Best Model Auto-Selected
                                                     ↓
                                          FastAPI Prediction API
                                                     ↓
                                       MLflow Experiment Tracking
```

---

## Tech Stack

| Layer | Tools |
|---|---|
| Stream Ingestion | Apache Kafka (KRaft mode) |
| Storage | PostgreSQL |
| Data Versioning | DVC + Git |
| Data Quality | pandas custom validation |
| Feature Engineering | scikit-learn, pandas, numpy |
| Model Training | RandomForest, XGBoost, LogisticRegression |
| Experiment Tracking | MLflow 3.13.0 |
| Model Registry | MLflow Model Registry |
| API Serving | FastAPI + uvicorn |
| Containerization | Docker + Docker Compose |
| Networking | Custom Docker bridge network |

---

## Project Structure

```
mlops-pipeline/
├── kafka_pipeline/
│   ├── docker-compose.yml   # Kafka + PostgreSQL + MLflow containers
│   ├── producer.py          # Generates synthetic transaction data
│   ├── consumer.py          # Reads from Kafka, stores to PostgreSQL
│   ├── extract.py           # Extracts data from PostgreSQL to CSV
│   ├── validate.py          # 4-check data validation pipeline
│   ├── features.py          # Feature engineering pipeline
│   └── train.py             # Multi-model training + MLflow logging
├── fastapi/
│   └── main.py              # FastAPI prediction API
├── data/
│   ├── raw/                 # DVC tracked
│   ├── validated/           # DVC tracked
│   └── processed/           # DVC tracked
├── .env.example             # Environment variable template
├── .gitignore
└── README.md
```

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd mlops-pipeline
```

### 2. Create Environment File

```bash
cp .env.example .env
```

Edit `.env` with your credentials.

### 3. Create and Activate Virtual Environment

```bash
cd kafka_pipeline
python -m venv venv
venv\Scripts\activate.bat       # Windows
source venv/bin/activate        # Linux/Mac
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Start Docker Containers

```bash
cd kafka_pipeline
docker-compose up -d
```

Verify all 3 containers are running:

```bash
docker ps
```

### 6. Create Kafka Topic

```bash
docker exec -it kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server localhost:9092 \
  --create --topic transactions \
  --partitions 1 --replication-factor 1
```

### 7. Run the Pipeline

```bash
# Step 1 - Generate and ingest data
python producer.py
python consumer.py

# Step 2 - Extract from PostgreSQL
python extract.py

# Step 3 - Validate data
python validate.py

# Step 4 - Feature engineering
python features.py

# Step 5 - Train models
python train.py
```

### 8. Start FastAPI Server

```bash
cd ../fastapi
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/predict` | POST | Predict transaction status |
| `/docs` | GET | Swagger UI |

### Example Prediction Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_name": 1,
    "amount": 0.15,
    "hour": 0.5,
    "day_of_week": 0.4,
    "day_of_month": 0.6,
    "is_weekend": 0,
    "cat_clothing": 0,
    "cat_electronics": 0,
    "cat_food": 0,
    "cat_groceries": 1,
    "cat_healthcare": 0,
    "cat_transport": 0,
    "is_high_value": 1
  }'
```

### Example Response

```json
{
  "prediction": "success",
  "confidence": 0.8211,
  "probabilities": {
    "failed": 0.1689,
    "pending": 0.0100,
    "success": 0.8211
  },
  "model_used": "RandomForestClassifier"
}
```

---

## MLflow UI

Open `http://localhost:5000` to view:
- All experiment runs with metrics
- Model comparison across RandomForest, XGBoost, LogisticRegression
- Registered models with version history
- Per-prediction audit trail

---

## Metrics Tracked

| Metric | Description |
|---|---|
| accuracy | Overall correct predictions |
| f1_weighted | F1 score weighted by class support |
| precision_weighted | Precision weighted by class support |
| recall_weighted | Recall weighted by class support |

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| DB_HOST | PostgreSQL host | localhost |
| DB_PORT | PostgreSQL port | 5432 |
| DB_NAME | Database name | mlops_db |
| DB_USER | Database user | mlops_user |
| DB_PASSWORD | Database password | mlops_pass |
| KAFKA_BOOTSTRAP_SERVERS | Kafka broker address | localhost:9092 |
| KAFKA_TOPIC | Kafka topic name | transactions |
| MLFLOW_URI | MLflow tracking server | http://localhost:5000 |
| EXPERIMENT | MLflow experiment name | transaction_status_prediction |