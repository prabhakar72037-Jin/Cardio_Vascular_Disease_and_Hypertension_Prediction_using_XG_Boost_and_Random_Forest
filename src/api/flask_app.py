"""
Flask API for CVD & HT Risk Prediction

Provides REST API endpoints for making predictions and generating SHAP explanations.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import json
import os
import sys
from typing import Dict, Any
import warnings

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.device_config import DeviceConfig
from explainability.shap_analyzer import SHAPAnalyzer

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables for loaded models
MODELS = {}
FEATURE_SELECTORS = {}
BEST_MODELS_INFO = {}
DEVICE_INFO = None


def load_all_models():
    """Load all models and feature selectors at startup"""
    global MODELS, FEATURE_SELECTORS, BEST_MODELS_INFO, DEVICE_INFO
    
    print("\n" + "="*80)
    print("LOADING MODELS AND CONFIGURATIONS")
    print("="*80)
    
    # Get device info
    DEVICE_INFO = DeviceConfig.get_device()
    print(f"\nDevice: {DEVICE_INFO['name']} ({DEVICE_INFO['type'].upper()})")
    
    # Load feature selectors
    print("\nLoading feature selectors...")
    FEATURE_SELECTORS['cvd'] = joblib.load('models/feature_selector_cvd.pkl')
    FEATURE_SELECTORS['ht'] = joblib.load('models/feature_selector_ht.pkl')
    print("✓ Feature selectors loaded")
    
    # Load all trained models
    print("\nLoading models...")
    model_files = {
        'random_forest_cvd': 'models/random_forest_cvd.pkl',
        'random_forest_ht': 'models/random_forest_ht.pkl',
        'xgboost_cvd': 'models/xgboost_cvd.pkl',
        'xgboost_ht': 'models/xgboost_ht.pkl',
    }
    
    for model_name, model_path in model_files.items():
        if os.path.exists(model_path):
            MODELS[model_name] = joblib.load(model_path)
            print(f"✓ Loaded {model_name}")
        else:
            print(f"✗ Warning: {model_name} not found at {model_path}")
    
    # Load best models info
    best_models_path = 'best_models/model_comparison.json'
    if os.path.exists(best_models_path):
        with open(best_models_path, 'r') as f:
            comparison_data = json.load(f)
            BEST_MODELS_INFO = comparison_data.get('best_models', {})
        print("\n✓ Best models info loaded")
    
    print("\n" + "="*80)
    print(f"API READY - {len(MODELS)} models loaded")
    print("="*80 + "\n")


def preprocess_features(features: Dict[str, Any], prediction_type: str) -> pd.DataFrame:
    """
    Preprocess input features using feature selector
    
    Args:
        features: Dictionary of feature values
        prediction_type: 'cvd' or 'ht'
    
    Returns:
        pd.DataFrame: Preprocessed features
    """
    # Convert to DataFrame
    df = pd.DataFrame([features])
    
    # Apply feature selection
    selector = FEATURE_SELECTORS[prediction_type]
    df_selected = selector.transform(df)
    
    return df_selected


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'device': DEVICE_INFO['type'],
        'device_name': DEVICE_INFO['name'],
        'models_loaded': len(MODELS),
        'available_models': list(MODELS.keys())
    })


@app.route('/api/predict/cvd', methods=['POST'])
def predict_cvd():
    """
    Predict CVD risk
    
    Expected JSON body:
    {
        "model_type": "random_forest" | "xgboost" | "best",
        "features": {
            "age": int,
            "height": int,
            "weight": float,
            "gender": int,
            "ap_hi": int,
            "ap_lo": int,
            "cholesterol": int,
            "gluc": int,
            "smoke": int,
            "alco": int,
            "active": int
        }
    }
    """
    try:
        data = request.json
        model_type = data.get('model_type', 'best')
        features = data.get('features', {})
        
        # Validate features
        required_features = ['age', 'height', 'weight', 'gender', 'ap_hi', 'ap_lo',
                           'cholesterol', 'gluc', 'smoke', 'alco', 'active']
        missing = [f for f in required_features if f not in features]
        if missing:
            return jsonify({'error': f'Missing features: {missing}'}), 400
        
        # Determine which model to use
        if model_type == 'best':
            model_name = BEST_MODELS_INFO['cvd']['model_name']
        elif model_type == 'random_forest':
            model_name = 'random_forest_cvd'
        elif model_type == 'xgboost':
            model_name = 'xgboost_cvd'
        else:
            return jsonify({'error': f'Unknown model type: {model_type}'}), 400
        
        # Load model
        if model_name not in MODELS:
            return jsonify({'error': f'Model not found: {model_name}'}), 404
        
        model_obj = MODELS[model_name]
        
        # Extract actual model (handle trainer wrapper)
        if hasattr(model_obj, 'model'):
            model = model_obj.model
        else:
            model = model_obj
        
        # Preprocess features
        X = preprocess_features(features, 'cvd')
        
        # Make prediction
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1])
        
        # Determine risk level
        risk_level = 'High' if prediction == 1 else 'Low'
        
        return jsonify({
            'prediction': prediction,
            'probability': probability,
            'risk_level': risk_level,
            'model_used': model_name,
            'confidence': max(probability, 1 - probability)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict/ht', methods=['POST'])
def predict_ht():
    """
    Predict Hypertension risk
    
    Expected JSON body:
    {
        "model_type": "random_forest" | "xgboost" | "best",
        "features": {
            "age": int,
            "height": int,
            "weight": float,
            "gender": int,
            "cholesterol": int,
            "gluc": int,
            "smoke": int,
            "alco": int,
            "active": int
        }
    }
    Note: ap_hi and ap_lo are NOT included for HT prediction
    """
    try:
        data = request.json
        model_type = data.get('model_type', 'best')
        features = data.get('features', {})
        
        # Validate features (no BP for HT prediction)
        required_features = ['age', 'height', 'weight', 'gender',
                           'cholesterol', 'gluc', 'smoke', 'alco', 'active']
        missing = [f for f in required_features if f not in features]
        if missing:
            return jsonify({'error': f'Missing features: {missing}'}), 400
        
        # Determine which model to use
        if model_type == 'best':
            model_name = BEST_MODELS_INFO['ht']['model_name']
        elif model_type == 'random_forest':
            model_name = 'random_forest_ht'
        elif model_type == 'xgboost':
            model_name = 'xgboost_ht'
        else:
            return jsonify({'error': f'Unknown model type: {model_type}'}), 400
        
        # Load model
        if model_name not in MODELS:
            return jsonify({'error': f'Model not found: {model_name}'}), 404
        
        model_obj = MODELS[model_name]
        
        # Extract actual model
        if hasattr(model_obj, 'model'):
            model = model_obj.model
        else:
            model = model_obj
        
        # Preprocess features
        X = preprocess_features(features, 'ht')
        
        # Make prediction
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1])
        
        # Determine risk level
        risk_level = 'High' if prediction == 1 else 'Low'
        
        return jsonify({
            'prediction': prediction,
            'probability': probability,
            'risk_level': risk_level,
            'model_used': model_name,
            'confidence': max(probability, 1 - probability)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/models/best', methods=['GET'])
def get_best_models():
    """Get information about best models"""
    return jsonify(BEST_MODELS_INFO)


@app.route('/api/models/info/<prediction_type>/<model_type>', methods=['GET'])
def get_model_info(prediction_type, model_type):
    """
    Get information about a specific model
    
    Args:
        prediction_type: 'cvd' or 'ht'
        model_type: 'random_forest' or 'xgboost'
    """
    try:
        model_name = f"{model_type}_{prediction_type}"
        
        if model_name not in MODELS:
            return jsonify({'error': f'Model not found: {model_name}'}), 404
        
        model_obj = MODELS[model_name]
        
        # Get model info
        info = {
            'model_name': model_name,
            'prediction_type': prediction_type,
            'model_type': model_type,
        }
        
        # Add training scores if available
        if hasattr(model_obj, 'test_score') and model_obj.test_score:
            info['test_scores'] = model_obj.test_score
        
        if hasattr(model_obj, 'cv_scores') and model_obj.cv_scores:
            info['cv_scores'] = model_obj.cv_scores
        
        return jsonify(info)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def main():
    """Run Flask app"""
    # Load models at startup
    load_all_models()
    
    # Run app
    print("\nStarting Flask API server...")
    print("API will be available at: http://localhost:5000")
    print("\nAvailable endpoints:")
    print("  GET  /api/health")
    print("  POST /api/predict/cvd")
    print("  POST /api/predict/ht")
    print("  GET  /api/models/best")
    print("  GET  /api/models/info/<prediction_type>/<model_type>")
    print("\nPress CTRL+C to stop the server\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)


if __name__ == '__main__':
    main()