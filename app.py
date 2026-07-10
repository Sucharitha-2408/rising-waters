import os
import sqlite3
import json
import pandas as pd
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for
from datetime import datetime

app = Flask(__name__)

# Paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "database.db")
MODEL_PATH = os.path.join(BASE_DIR, "models", "flood_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "flood.csv")

# Load ML Model and Scaler
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Successfully loaded model and scaler.")
except Exception as e:
    model = None
    scaler = None
    print(f"Error loading model or scaler: {e}. Please ensure train_model.py has run successfully.")

# Load Model Metrics
try:
    with open(METRICS_PATH, 'r') as f:
        model_metrics = json.load(f)
except Exception as e:
    model_metrics = {}
    print(f"Error loading model metrics: {e}")

# SQLite Database Functions
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            annual_rainfall REAL,
            jan_rainfall REAL, feb_rainfall REAL, mar_rainfall REAL, apr_rainfall REAL,
            may_rainfall REAL, jun_rainfall REAL, jul_rainfall REAL, aug_rainfall REAL,
            sep_rainfall REAL, oct_rainfall REAL, nov_rainfall REAL, dec_rainfall REAL,
            cloud_visibility REAL,
            temperature REAL,
            humidity REAL,
            prediction INTEGER,
            probability REAL,
            risk_level TEXT
        )
    """)
    conn.commit()
    conn.close()

# Initialize DB
init_db()

@app.route('/')
@app.route('/home')
def home():
    # Fetch count of predictions
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) as count FROM predictions")
    prediction_count = cursor.fetchone()['count']
    
    # Calculate some dashboard values if records exist
    cursor.execute("SELECT AVG(annual_rainfall) as avg_annual FROM predictions")
    avg_annual = cursor.fetchone()['avg_annual']
    avg_annual = round(avg_annual, 2) if avg_annual else 0.0
    
    conn.close()
    
    best_algorithm = model_metrics.get('best_algorithm', 'N/A')
    best_accuracy = model_metrics.get('best_accuracy', 0.0) * 100
    
    return render_template(
        'index.html',
        prediction_count=prediction_count,
        avg_annual_pred=avg_annual,
        best_algorithm=best_algorithm,
        best_accuracy=round(best_accuracy, 2)
    )

@app.route('/predict')
def predict_page():
    # Define some monthly rainfall preset profiles for the user to select
    presets = [
        {
            "name": "Heavy Monsoon Profile (High Risk)",
            "cloud": "22.5", "temp": "24.2", "humidity": "94.5",
            "values": {
                "Jan_Rainfall": 5.2, "Feb_Rainfall": 8.0, "Mar_Rainfall": 12.5, "Apr_Rainfall": 35.0,
                "May_Rainfall": 95.0, "Jun_Rainfall": 410.5, "Jul_Rainfall": 580.0, "Aug_Rainfall": 520.0,
                "Sep_Rainfall": 405.0, "Oct_Rainfall": 185.0, "Nov_Rainfall": 42.0, "Dec_Rainfall": 8.5
            }
        },
        {
            "name": "Average Weather Profile (Low Risk)",
            "cloud": "78.4", "temp": "28.5", "humidity": "54.0",
            "values": {
                "Jan_Rainfall": 15.0, "Feb_Rainfall": 12.0, "Mar_Rainfall": 28.0, "Apr_Rainfall": 42.0,
                "May_Rainfall": 65.0, "Jun_Rainfall": 150.0, "Jul_Rainfall": 180.0, "Aug_Rainfall": 140.0,
                "Sep_Rainfall": 110.0, "Oct_Rainfall": 75.0, "Nov_Rainfall": 25.0, "Dec_Rainfall": 12.0
            }
        },
        {
            "name": "Moderate Monsoon Profile (Medium Risk)",
            "cloud": "48.2", "temp": "26.1", "humidity": "81.5",
            "values": {
                "Jan_Rainfall": 10.0, "Feb_Rainfall": 14.5, "Mar_Rainfall": 22.0, "Apr_Rainfall": 38.0,
                "May_Rainfall": 82.0, "Jun_Rainfall": 290.0, "Jul_Rainfall": 380.0, "Aug_Rainfall": 360.0,
                "Sep_Rainfall": 270.0, "Oct_Rainfall": 120.0, "Nov_Rainfall": 30.5, "Dec_Rainfall": 10.0
            }
        }
    ]
    return render_template('predict.html', presets=presets)

@app.route('/api/predict', methods=['POST'])
def run_predict_api():
    if not model or not scaler:
        return jsonify({"error": "ML Model or Scaler not loaded. Run train_model.py."}), 500
        
    try:
        data = request.get_json()
        
        # Features mapping
        feature_keys = [
            'Annual_Rainfall', 'Jan_Rainfall', 'Feb_Rainfall', 'Mar_Rainfall',
            'Apr_Rainfall', 'May_Rainfall', 'Jun_Rainfall', 'Jul_Rainfall',
            'Aug_Rainfall', 'Sep_Rainfall', 'Oct_Rainfall', 'Nov_Rainfall',
            'Dec_Rainfall', 'Cloud_Visibility', 'Temperature', 'Humidity'
        ]
        
        # Input validation
        features_values = []
        for key in feature_keys:
            if key not in data or data[key] is None:
                return jsonify({"error": f"Missing feature: {key}"}), 400
            features_values.append(float(data[key]))
            
        # Convert to numpy array and scale
        features_arr = np.array(features_values).reshape(1, -1)
        features_scaled = scaler.transform(features_arr)
        
        # Predict
        prediction = int(model.predict(features_scaled)[0])
        probabilities = model.predict_proba(features_scaled)[0]
        probability = float(probabilities[1]) # Prob of class 1 (Flood Likely)
        
        # Risk level determination based on probability
        if probability < 0.35:
            risk_level = "Safe"
        elif probability < 0.70:
            risk_level = "Moderate"
        else:
            risk_level = "High"
            
        # Save to SQLite Database
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO predictions (
                annual_rainfall, jan_rainfall, feb_rainfall, mar_rainfall, apr_rainfall,
                may_rainfall, jun_rainfall, jul_rainfall, aug_rainfall, sep_rainfall,
                oct_rainfall, nov_rainfall, dec_rainfall, cloud_visibility, temperature,
                humidity, prediction, probability, risk_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data['Annual_Rainfall'], data['Jan_Rainfall'], data['Feb_Rainfall'], data['Mar_Rainfall'],
            data['Apr_Rainfall'], data['May_Rainfall'], data['Jun_Rainfall'], data['Jul_Rainfall'],
            data['Aug_Rainfall'], data['Sep_Rainfall'], data['Oct_Rainfall'], data['Nov_Rainfall'],
            data['Dec_Rainfall'], data['Cloud_Visibility'], data['Temperature'], data['Humidity'],
            prediction, probability, risk_level
        ))
        conn.commit()
        conn.close()
        
        return jsonify({
            "prediction": prediction,
            "probability": probability,
            "risk_level": risk_level
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/dashboard')
def dashboard():
    # Fetch calculations from predictions table
    conn = get_db()
    cursor = conn.cursor()
    
    # 1. Total predictions
    cursor.execute("SELECT COUNT(*) as count FROM predictions")
    total_predictions = cursor.fetchone()['count']
    
    # 2. Risk distribution
    cursor.execute("SELECT risk_level, COUNT(*) as count FROM predictions GROUP BY risk_level")
    distribution = cursor.fetchall()
    risk_dist = {"Safe": 0, "Moderate": 0, "High": 0}
    for row in distribution:
        risk_dist[row['risk_level']] = row['count']
        
    # 3. Fetch past 10 predictions for quick visual list
    cursor.execute("SELECT id, timestamp, annual_rainfall, risk_level, probability FROM predictions ORDER BY id DESC LIMIT 10")
    recent_predictions = cursor.fetchall()
    
    conn.close()
    
    # Calculate historical average rainfall per month from the original dataset (flood.csv)
    avg_rainfall_profile = {}
    if os.path.exists(DATASET_PATH):
        try:
            df = pd.read_csv(DATASET_PATH)
            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            for m in months:
                avg_rainfall_profile[m] = round(float(df[m + '_Rainfall'].mean()), 2)
        except Exception as e:
            print(f"Error calculating average rainfall: {e}")
            
    best_algorithm = model_metrics.get('best_algorithm', 'N/A')
    best_accuracy = model_metrics.get('best_accuracy', 0.0)
    
    # Model comparison table
    model_comp = model_metrics.get('model_comparison', {})
    
    return render_template(
        'dashboard.html',
        total_predictions=total_predictions,
        risk_dist=risk_dist,
        recent_predictions=recent_predictions,
        avg_rainfall_profile=avg_rainfall_profile,
        best_algorithm=best_algorithm,
        best_accuracy=round(best_accuracy * 100, 2),
        model_comparison=model_comp
    )

@app.route('/admin')
def admin_portal():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions ORDER BY id DESC")
    records = cursor.fetchall()
    conn.close()
    return render_template('history.html', records=records)

@app.route('/admin/delete/<int:record_id>', methods=['POST'])
def delete_record(record_id):
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
        conn.commit()
        conn.close()
        return redirect(url_for('admin_portal'))
    except Exception as e:
        return f"Error: {e}", 500

@app.route('/admin/clear-all', methods=['POST'])
def clear_all_records():
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM predictions")
        conn.commit()
        conn.close()
        return redirect(url_for('admin_portal'))
    except Exception as e:
        return f"Error: {e}", 500

@app.route('/admin/export-csv')
def export_csv():
    try:
        conn = get_db()
        df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
        conn.close()
        
        # Save to temporary path inside the workspace
        export_path = os.path.join(BASE_DIR, "static", "prediction_history.csv")
        df.to_csv(export_path, index=False)
        
        return send_file(export_path, as_attachment=True, download_name="prediction_history.csv")
    except Exception as e:
        return f"Error exporting CSV: {e}", 500

if __name__ == '__main__':
    # Init DB and Run
    app.run(debug=True, host='0.0.0.0', port=5000)
