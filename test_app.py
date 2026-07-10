import urllib.request
import urllib.parse
import json
import sqlite3
import os

def test_routes():
    print("=== STARTING APP BACKEND AND DATABASE VERIFICATION ===")
    
    # 1. Test Homepage
    print("\n[1/6] Testing Homepage (http://127.0.0.1:5000/)...")
    try:
        response = urllib.request.urlopen("http://127.0.0.1:5000/")
        assert response.status == 200
        print("Success: Homepage loaded successfully.")
    except Exception as e:
        print(f"Error testing homepage: {e}")
        return False

    # 2. Test Predict Page
    print("\n[2/6] Testing Predict Page (http://127.0.0.1:5000/predict)...")
    try:
        response = urllib.request.urlopen("http://127.0.0.1:5000/predict")
        assert response.status == 200
        print("Success: Predict page loaded successfully.")
    except Exception as e:
        print(f"Error testing predict page: {e}")
        return False

    # 3. Test API High-Risk Prediction
    print("\n[3/6] Testing POST /api/predict (High Risk Monsoon Input)...")
    high_risk_data = {
        "Annual_Rainfall": 2355.0,
        "Jan_Rainfall": 5.2, "Feb_Rainfall": 8.0, "Mar_Rainfall": 12.5, "Apr_Rainfall": 35.0,
        "May_Rainfall": 95.0, "Jun_Rainfall": 410.5, "Jul_Rainfall": 580.0, "Aug_Rainfall": 520.0,
        "Sep_Rainfall": 405.0, "Oct_Rainfall": 185.0, "Nov_Rainfall": 42.0, "Dec_Rainfall": 8.5,
        "Cloud_Visibility": 22.5, "Temperature": 24.2, "Humidity": 94.5
    }
    try:
        req_data = json.dumps(high_risk_data).encode('utf-8')
        req = urllib.request.Request(
            "http://127.0.0.1:5000/api/predict",
            data=req_data,
            headers={'Content-Type': 'application/json'}
        )
        response = urllib.request.urlopen(req)
        assert response.status == 200
        res_json = json.loads(response.read().decode('utf-8'))
        print(f"API Output: {res_json}")
        assert res_json['prediction'] == 1
        assert res_json['risk_level'] == 'High'
        print("Success: High risk prediction correctly returned Flood Likely with High Risk.")
    except Exception as e:
        print(f"Error testing API High Risk: {e}")
        return False

    # 4. Test API Low-Risk Prediction
    print("\n[4/6] Testing POST /api/predict (Low Risk Dry Input)...")
    low_risk_data = {
        "Annual_Rainfall": 750.0,
        "Jan_Rainfall": 15.0, "Feb_Rainfall": 12.0, "Mar_Rainfall": 28.0, "Apr_Rainfall": 42.0,
        "May_Rainfall": 65.0, "Jun_Rainfall": 150.0, "Jul_Rainfall": 180.0, "Aug_Rainfall": 140.0,
        "Sep_Rainfall": 110.0, "Oct_Rainfall": 75.0, "Nov_Rainfall": 25.0, "Dec_Rainfall": 12.0,
        "Cloud_Visibility": 78.4, "Temperature": 28.5, "Humidity": 54.0
    }
    try:
        req_data = json.dumps(low_risk_data).encode('utf-8')
        req = urllib.request.Request(
            "http://127.0.0.1:5000/api/predict",
            data=req_data,
            headers={'Content-Type': 'application/json'}
        )
        response = urllib.request.urlopen(req)
        assert response.status == 200
        res_json = json.loads(response.read().decode('utf-8'))
        print(f"API Output: {res_json}")
        assert res_json['prediction'] == 0
        assert res_json['risk_level'] == 'Safe'
        print("Success: Low risk prediction correctly returned Flood Not Likely with Safe status.")
    except Exception as e:
        print(f"Error testing API Low Risk: {e}")
        return False

    # 5. Test Dashboard Page
    print("\n[5/6] Testing Dashboard Page (http://127.0.0.1:5000/dashboard)...")
    try:
        response = urllib.request.urlopen("http://127.0.0.1:5000/dashboard")
        assert response.status == 200
        print("Success: Dashboard loaded successfully.")
    except Exception as e:
        print(f"Error testing dashboard page: {e}")
        return False

    # 6. Test SQLite database direct entries
    print("\n[6/6] Verifying SQLite database prediction records...")
    db_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), "database.db")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id, timestamp, annual_rainfall, prediction, risk_level, probability FROM predictions ORDER BY id DESC LIMIT 2")
        rows = cursor.fetchall()
        print("Retrieved records from SQLite:")
        for r in rows:
            print(f"ID: {r[0]} | Time: {r[1]} | Annual Rain: {r[2]}mm | Prediction: {r[3]} | Risk: {r[4]} | Prob: {r[5]}")
        assert len(rows) == 2
        print("Success: SQLite successfully updated with prediction logs.")
        conn.close()
    except Exception as e:
        print(f"Error testing SQLite entries: {e}")
        return False

    print("\n=== ALL TEST CASES PASSED SUCCESSFULLY ===")
    return True

if __name__ == '__main__':
    test_routes()
