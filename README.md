# AquaShield: Machine Learning Flood Prediction System

AquaShield is a complete, end-to-end meteorological intelligence system that predicts the likelihood and probability of flood events. It leverages historical monthly rainfall and weather metrics to classify risks and recommends preemptive security procedures.

The application trains and compares multiple machine learning classification algorithms, deploying the highest performing model (XGBoost Classifier at **98.30%** accuracy) using a Flask web application with a glassmorphic dark-mode interface.

---

## Technical Architecture

```mermaid
graph TD
    A[Meteorological Sensor / User Input] --> B(Flask Web Interface)
    B -->|Fetch Request| C[app.py API Endpoint]
    C -->|Extracts Data| D[Standard Scaler / scaler.pkl]
    D -->|Normalized Features| E[XGBoost Classifier / flood_model.pkl]
    E -->|Confidence Score| F[Probability & Decision Pipeline]
    F -->|Risk Classification| G[SQLite Database / database.db]
    F -->|JSON Response| B
    B -->|Renders UI Result| H[Result Cards & Guidance]
```

### Flowchart: Execution Pipeline

```mermaid
flowchart TD
    Start([Start]) --> ReadInput[Read Monthly Rainfall & Weather inputs]
    ReadInput --> Validate[Verify inputs range & completeness]
    Validate -->|Invalid| AlertError[Display error alert]
    Validate -->|Valid| LoadModels[Load Scaler and Classifier Model]
    LoadModels --> Scale[Scale features using StandardScaler]
    Scale --> Predict[Execute predict_proba via ML Model]
    Predict --> DBWrite[Save prediction history details to SQLite database]
    DBWrite --> DetermineRisk{Probability Threshold}
    DetermineRisk -->|< 35%| Safe[Set Risk Level: Safe / Green Card]
    DetermineRisk -->|35% to 70%| Mod[Set Risk Level: Moderate / Orange Card]
    DetermineRisk -->|>= 70%| Danger[Set Risk Level: High / Red Card]
    Safe --> Render[Show Result Card & Recommendations on UI]
    Mod --> Render
    Danger --> Render
    Render --> End([End])
```

### Sequence Diagram: Prediction Loop

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Frontend as HTML / JS Interface
    participant Backend as Flask Server (app.py)
    participant SQLite as Database (database.db)
    participant ML as XGBoost Classifier

    User->>Frontend: Select preset profile or input weather data
    User->>Frontend: Click "Run Risk Prediction Model"
    Frontend->>Frontend: Display loading spinner screen
    Frontend->>Backend: POST JSON request (API)
    Backend->>ML: Pass scaled parameters array
    ML-->>Backend: Return classification output & probabilities
    Backend->>SQLite: Insert prediction transaction record
    Backend-->>Frontend: Return prediction, confidence, and risk level
    Frontend->>Frontend: Dismiss loading spinner
    Frontend-->>User: Slide in color-coded result card & advice
```

### Entity-Relationship Diagram (ERD)

```mermaid
erDiagram
    PREDICTIONS {
        int id PK
        datetime timestamp
        float annual_rainfall
        float jan_rainfall
        float feb_rainfall
        float mar_rainfall
        float apr_rainfall
        float may_rainfall
        float jun_rainfall
        float jul_rainfall
        float aug_rainfall
        float sep_rainfall
        float oct_rainfall
        float nov_rainfall
        float dec_rainfall
        float cloud_visibility
        float temperature
        float humidity
        int prediction
        float probability
        string risk_level
    }
```

---

## Machine Learning Benchmarks

The machine learning models are trained on `dataset/flood.csv` using an 80/20 train-test split. Evaluation results are saved in `models/model_metrics.json`.

| Algorithm | Accuracy | Precision | Recall | F1-Score | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost Classifier** | **98.30%** | **98.16%** | **97.40%** | **97.78%** | **Deployed (Best)** |
| Random Forest Classifier | 97.30% | 96.85% | 96.09% | 96.47% | Backup |
| Decision Tree Classifier | 95.30% | 92.23% | 95.83% | 94.00% | Benchmark |
| K-Nearest Neighbors (KNN) | 89.30% | 89.68% | 81.51% | 85.40% | Benchmark |

---

## Folder Structure

```
FloodPrediction/
│
├── dataset/
│      flood.csv                  # 5000 generated meteorological records
│
├── models/
│      flood_model.pkl            # Deployed XGBoost classifier model
│      scaler.pkl                 # Fitted StandardScaler checkpoint
│      model_metrics.json         # Evaluation benchmarks for all models
│      roc_data.json              # Saved ROC curve coordinates
│
├── static/
│      css/
│           styles.css            # Custom glassmorphism stylesheet
│      js/
│           main.js               # Preset loader, forms handler & AJAX call
│      images/
│           missing_values_heatmap.png
│           correlation_matrix.png
│           distributions.png
│           monthly_rainfall_analysis.png
│           flood_distribution.png
│           feature_importance.png
│           roc_curve.png
│           confusion_matrix_best.png
│
├── templates/
│      base.html                  # Global layout with shared navbar & footer
│      index.html                 # Homepage with quick metrics & feature cards
│      predict.html               # Multi-parameter input interface & result drawer
│      dashboard.html             # Model metrics benchmarks & charts
│      history.html               # Admin history logger panel
│
├── notebook/
│      FloodPrediction.ipynb      # Step-by-step EDA and training notebook
│
├── app.py                        # Flask server execution backend
├── train_model.py                # Modeling comparison execution pipeline
├── generate_dataset.py           # Meteorological dataset generation script
├── requirements.txt              # Project package list
├── Procfile                      # Production process script
├── runtime.txt                   # Gunicorn Python runtime
├── manifest.yml                  # IBM Cloud Foundry manifest file
└── database.db                   # SQLite database (autogenerated)
```

---

## Local Installation Guide

### Prerequisites
Make sure you have **Python 3.8+** installed.

### Setup and Execution

1. **Clone or navigate to the directory**:
   ```bash
   cd FloodPrediction
   ```

2. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify / Train Models**:
   The pre-trained checkpoints are already available, but if you wish to run the entire pipeline again:
   ```bash
   python generate_dataset.py
   python train_model.py
   ```

5. **Start Flask Server**:
   ```bash
   python app.py
   ```

6. Open your web browser and navigate to: **[http://localhost:5000](http://localhost:5000)**

---

## IBM Cloud Deployment Guide

The application is fully prepared for Cloud Foundry environments like IBM Cloud.

### Deploying via Cloud Foundry CLI

1. **Login to IBM Cloud**:
   ```bash
   ibmcloud login --sso
   ```

2. **Target your Cloud Foundry org and space**:
   ```bash
   ibmcloud target --cf
   ```

3. **Deploy using manifest**:
   The deployment uses the pre-configured [manifest.yml](file:///C:/Users/M.%20Sucharitha/.gemini/antigravity/scratch/FloodPrediction/manifest.yml), [Procfile](file:///C:/Users/M.%20Sucharitha/.gemini/antigravity/scratch/FloodPrediction/Procfile), and [runtime.txt](file:///C:/Users/M.%20Sucharitha/.gemini/antigravity/scratch/FloodPrediction/runtime.txt) in the folder root. Run:
   ```bash
   ibmcloud cf push
   ```

4. Once the push completes successfully, the terminal will print the deployment URL (e.g., `https://flood-prediction-system-xxxx.mybluemix.net`). Open this URL to access your deployed dashboard.
