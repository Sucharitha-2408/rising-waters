import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Non-interactive backend to avoid GUI window opening
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)

# Classifiers
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

def train_and_evaluate(dataset_path, models_dir, images_dir):
    print("Starting Model Training and Evaluation Pipeline...")
    
    # Create directories if they don't exist
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    
    # 1. Load Dataset
    print("Loading dataset...")
    df = pd.read_csv(dataset_path)
    print(f"Dataset shape: {df.shape}")
    
    # 2. Data Preprocessing
    print("Checking for missing values and duplicates...")
    missing_values = df.isnull().sum().sum()
    print(f"Total missing values: {missing_values}")
    
    duplicates = df.duplicated().sum()
    print(f"Total duplicate rows: {duplicates}")
    if duplicates > 0:
        df = df.drop_duplicates()
        print(f"Removed {duplicates} duplicate rows. New shape: {df.shape}")
        
    # Generate Missing Values Heatmap (even if 0, it validates dataset completeness)
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis')
    plt.title("Missing Values Heatmap (Yellow indicates missing data)")
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'missing_values_heatmap.png'), dpi=150)
    plt.close()
    
    # Correlation Matrix
    plt.figure(figsize=(14, 10))
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'correlation_matrix.png'), dpi=150)
    plt.close()
    
    # Distribution of Annual Rainfall, Temperature and Humidity
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df['Annual_Rainfall'], kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title('Annual Rainfall Distribution')
    sns.histplot(df['Temperature'], kde=True, ax=axes[1], color='salmon')
    axes[1].set_title('Temperature Distribution')
    sns.histplot(df['Humidity'], kde=True, ax=axes[2], color='lightgreen')
    axes[2].set_title('Humidity Distribution')
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'distributions.png'), dpi=150)
    plt.close()
    
    # Monthly Rainfall Analysis (Average Rainfall per Month)
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_cols = [m + '_Rainfall' for m in months]
    monthly_avg = df[monthly_cols].mean()
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x=months, y=monthly_avg.values, palette='Blues_r')
    plt.title('Average Monthly Rainfall')
    plt.xlabel('Month')
    plt.ylabel('Rainfall (mm)')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'monthly_rainfall_analysis.png'), dpi=150)
    plt.close()
    
    # Flood Distribution Plot
    plt.figure(figsize=(6, 5))
    sns.countplot(x='Flood', data=df, palette='Set2')
    plt.title('Flood Occurrences Distribution (0 = No Flood, 1 = Flood)')
    plt.xticks([0, 1], ['No Flood', 'Flood'])
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'flood_distribution.png'), dpi=150)
    plt.close()
    
    # Pair plots for selected subset of features to avoid massive slow computation
    plt.figure(figsize=(10, 8))
    pairplot_features = ['Annual_Rainfall', 'Cloud_Visibility', 'Temperature', 'Humidity', 'Flood']
    sns.pairplot(df[pairplot_features], hue='Flood', palette='husl', diag_kind='kde')
    plt.savefig(os.path.join(images_dir, 'pair_plot.png'), dpi=150)
    plt.close('all')
    
    # Split Features and Target
    X = df.drop(columns=['Flood'])
    y = df['Flood']
    
    # Train-test split (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Feature Scaling using StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    # Initialize models
    models = {
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False)
    }
    
    results = {}
    roc_data = {}
    
    plt.figure(figsize=(10, 8))
    
    # Iterate through models, train, predict, evaluate
    for name, model in models.items():
        print(f"Training model: {name}...")
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        results[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }
        
        print(f"[{name}] Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        
        # ROC Curve
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.4f})')
            roc_data[name] = {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'auc': roc_auc
            }
            
    # Finalize ROC plot
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'roc_curve.png'), dpi=150)
    plt.close()
    
    # Save ROC data for any potential dynamic front-end chart rendering
    with open(os.path.join(models_dir, 'roc_data.json'), 'w') as f:
        json.dump(roc_data, f)
        
    # Select Best Model based on Highest Accuracy
    best_model_name = max(results, key=lambda k: results[k]['accuracy'])
    best_model = models[best_model_name]
    best_accuracy = results[best_model_name]['accuracy']
    
    print(f"\n--- Best Performing Model: {best_model_name} with Accuracy {best_accuracy:.4f} ---")
    
    # Save best model
    model_path = os.path.join(models_dir, 'flood_model.pkl')
    joblib.dump(best_model, model_path)
    print(f"Saved best model {best_model_name} to {model_path}")
    
    # Save confusion matrix plot for the BEST model
    plt.figure(figsize=(7, 6))
    best_cm = np.array(results[best_model_name]['confusion_matrix'])
    sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=['No Flood', 'Flood'], yticklabels=['No Flood', 'Flood'])
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.title(f'Confusion Matrix: {best_model_name} (Best Model)')
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'confusion_matrix_best.png'), dpi=150)
    plt.close()
    
    # Feature Importance for the best model (RF or XGBoost or DT, since KNN doesn't have it)
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        features = X.columns
        
        plt.figure(figsize=(12, 6))
        sns.barplot(x=importances[indices], y=features[indices], palette="viridis")
        plt.title(f"Feature Importances - {best_model_name}")
        plt.xlabel("Importance Score")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(os.path.join(images_dir, 'feature_importance.png'), dpi=150)
        plt.close()
    else:
        # Fallback to Random Forest feature importance if best model doesn't support it (e.g. KNN)
        rf_model = models['Random Forest']
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        features = X.columns
        
        plt.figure(figsize=(12, 6))
        sns.barplot(x=importances[indices], y=features[indices], palette="viridis")
        plt.title(f"Feature Importances - Random Forest (Fallback)")
        plt.xlabel("Importance Score")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(os.path.join(images_dir, 'feature_importance.png'), dpi=150)
        plt.close()
        
    # Write model metrics summary JSON for Flask App dashboard
    metrics_summary = {
        'best_algorithm': best_model_name,
        'best_accuracy': best_accuracy,
        'model_comparison': results
    }
    
    with open(os.path.join(models_dir, 'model_metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=4)
    print("Metrics summary saved to models/model_metrics.json")
    
    # Print comparison table in markdown-like format
    print("\n--- MODEL PERFORMANCE COMPARISON TABLE ---")
    print(f"{'Algorithm':<22} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 72)
    for name, metrics in results.items():
        print(f"{name:<22} | {metrics['accuracy']:<10.4f} | {metrics['precision']:<10.4f} | {metrics['recall']:<10.4f} | {metrics['f1_score']:<10.4f}")
    print("-" * 72)
    
if __name__ == '__main__':
    train_and_evaluate(
        dataset_path="C:/Users/M. Sucharitha/.gemini/antigravity/scratch/FloodPrediction/dataset/flood.csv",
        models_dir="C:/Users/M. Sucharitha/.gemini/antigravity/scratch/FloodPrediction/models",
        images_dir="C:/Users/M. Sucharitha/.gemini/antigravity/scratch/FloodPrediction/static/images"
    )
