# Quick Start Guide - CVD & HT Risk Prediction System

Get up and running in 5 minutes!

## Prerequisites

- Python 3.9 installed
- Dataset: `CVD&HT_DataSet.csv` in `data/` folder
- Terminal/Command Prompt

---

## 🚀 Quick Setup (5 Steps)

### Step 1: Navigate to Project Directory

```bash
cd /Users/prabhakar.nayak/Desktop/CVD&HT_predictions
```

### Step 2: Create Virtual Environment

```bash
python3.9 -m venv venv
```

### Step 3: Activate Virtual Environment

**macOS/Linux:**
```bash
source venv/bin/activate
```

**Windows:**
```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** This may take 5-10 minutes depending on your internet speed.

### Step 5: Train Models

```bash
python train_all_models.py
```

**Note:** Training takes 10-30 minutes depending on your hardware.

---

## ✅ You're Ready!

After training completes, you can use the system in 3 ways:

### Option 1: Streamlit UI (Recommended)

```bash
streamlit run src/ui/streamlit_app.py
```

Then open your browser to: http://localhost:8501

**Features:**
- ✅ Interactive web interface
- ✅ CVD & HT prediction
- ✅ Model selection (RF/XGB/Best)
- ✅ SHAP explanations
- ✅ Visual results

---

### Option 2: Flask API

```bash
python src/api/flask_app.py
```

API available at: http://localhost:5000

**Test with curl:**

```bash
# CVD Prediction
curl -X POST http://localhost:5000/api/predict/cvd \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "best",
    "features": {
      "age": 18000,
      "height": 170,
      "weight": 75.0,
      "gender": 2,
      "ap_hi": 120,
      "ap_lo": 80,
      "cholesterol": 1,
      "gluc": 1,
      "smoke": 0,
      "alco": 0,
      "active": 1
    }
  }'

# HT Prediction
curl -X POST http://localhost:5000/api/predict/ht \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "best",
    "features": {
      "age": 18000,
      "height": 170,
      "weight": 75.0,
      "gender": 2,
      "cholesterol": 1,
      "gluc": 1,
      "smoke": 0,
      "alco": 0,
      "active": 1
    }
  }'
```

---

### Option 3: Python Script

```python
import joblib
import pandas as pd

# Load model and feature selector
model = joblib.load('best_models/best_cvd_model.pkl')
selector = joblib.load('models/feature_selector_cvd.pkl')

# Prepare features
features = {
    'age': 18000,
    'height': 170,
    'weight': 75.0,
    'gender': 2,
    'ap_hi': 120,
    'ap_lo': 80,
    'cholesterol': 1,
    'gluc': 1,
    'smoke': 0,
    'alco': 0,
    'active': 1
}

# Transform and predict
X = pd.DataFrame([features])
X_selected = selector.transform(X)

if hasattr(model, 'model'):
    prediction = model.model.predict(X_selected)[0]
    probability = model.model.predict_proba(X_selected)[0][1]
else:
    prediction = model.predict(X_selected)[0]
    probability = model.predict_proba(X_selected)[0][1]

print(f"Prediction: {'High Risk' if prediction == 1 else 'Low Risk'}")
print(f"Probability: {probability:.2%}")
```

---

## 📊 What Gets Created

After running `python train_all_models.py`:

```
CVD&HT_predictions/
├── models/                          # All 4 trained models
│   ├── random_forest_cvd.pkl
│   ├── random_forest_ht.pkl
│   ├── xgboost_cvd.pkl
│   ├── xgboost_ht.pkl
│   ├── feature_selector_cvd.pkl
│   └── feature_selector_ht.pkl
│
├── best_models/                     # Best performing models
│   ├── best_cvd_model.pkl
│   ├── best_ht_model.pkl
│   └── model_comparison.json
│
└── outputs/
    ├── plots/
    │   ├── eda/                    # EDA visualizations
    │   ├── outliers/               # Outlier analysis
    │   └── shap/                   # SHAP plots
    └── reports/                    # Analysis reports
```

---

## 🔧 Optional: Generate SHAP Plots

```bash
python src/explainability/shap_analyzer.py
```

This generates:
- Summary plots for all 4 models
- Force plots for sample predictions
- Saved to `outputs/plots/shap/`

---

## 📱 Using the Streamlit UI

1. **Select Prediction Type**: CVD or HT
2. **Select Model**: Best Model, Random Forest, or XGBoost
3. **Enter Patient Data**:
   - Age (in days, e.g., 18000 ≈ 49 years)
   - Height, Weight, Gender
   - Cholesterol, Glucose levels
   - Blood pressure (for CVD only)
   - Lifestyle factors
4. **Click "Predict Risk"**
5. **View Results**:
   - Risk level (High/Low)
   - Confidence score
   - SHAP explanations
   - Feature contributions

---

## 🐛 Troubleshooting

### "Model not found" error
**Solution:** Run `python train_all_models.py` first

### "No module named 'skrebate'"
**Solution:** 
```bash
pip install skrebate
```

### "CUDA not available" (for GPU users)
**Solution:** This is normal if you don't have NVIDIA GPU. The system will use CPU automatically.

### Port already in use (5000 or 8501)
**Solution:**
```bash
# For Streamlit (use different port)
streamlit run src/ui/streamlit_app.py --server.port 8502

# For Flask
# Edit src/api/flask_app.py and change port number
```

### Memory error during training
**Solution:** Reduce `background_samples` in SHAP analyzer or use a smaller subset of data

---

## 📚 Next Steps

1. ✅ Explore different models in the UI
2. ✅ Try predictions with different patient profiles
3. ✅ Analyze SHAP explanations
4. ✅ Check model comparison report: `best_models/model_comparison.json`
5. ✅ Review detailed architecture: [`ARCHITECTURE.md`](ARCHITECTURE.md)

---

## 🎯 Feature Values Guide

### Age
- Input in **days** (multiply years × 365)
- Example: 49 years = 17,885 days

### Gender
- Female = 1
- Male = 2

### Cholesterol & Glucose
- Normal = 1
- Above Normal = 2
- Well Above Normal = 3

### Binary Features (0 or 1)
- Smoking: 0 = No, 1 = Yes
- Alcohol: 0 = No, 1 = Yes
- Physical Activity: 0 = No, 1 = Yes

### Blood Pressure (CVD only)
- Systolic (ap_hi): Normal ~120 mmHg
- Diastolic (ap_lo): Normal ~80 mmHg

---

## 💡 Tips

1. **Use "Best Model"** for most accurate predictions
2. **Check SHAP plots** to understand why a prediction was made
3. **Compare models** to see performance differences
4. **Monitor device info** to see if GPU is being used

---

## ✨ Success Indicators

You'll know everything is working when:

1. ✅ Training completes without errors
2. ✅ 4 model files created in `models/`
3. ✅ 2 best model files in `best_models/`
4. ✅ SHAP plots in `outputs/plots/shap/`
5. ✅ Streamlit UI loads and accepts predictions
6. ✅ Predictions show risk level and SHAP explanations

---

**Happy Predicting! 🎉**

For detailed information, see [`README.md`](README.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md)