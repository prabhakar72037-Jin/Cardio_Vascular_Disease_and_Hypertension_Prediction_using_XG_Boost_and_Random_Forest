# CVD & HT Risk Prediction System - Architecture Document

## Project Overview

An end-to-end machine learning system for predicting Cardiovascular Disease (CVD) and Hypertension (HT) risk using ensemble methods (Random Forest and XGBoost) with SHAP-based explainability.

---

## System Architecture

### High-Level Architecture

```mermaid
graph TB
    A[Data Layer] --> B[Preprocessing Layer]
    B --> C[Feature Engineering Layer]
    C --> D[Model Training Layer]
    D --> E[Model Evaluation Layer]
    E --> F[Model Persistence Layer]
    F --> G[API Layer - Flask]
    G --> H[UI Layer - Streamlit]
    
    subgraph Data Layer
        A1[CSV Dataset]
        A2[Device Config]
    end
    
    subgraph Model Training Layer
        D1[RF - CVD]
        D2[RF - HT]
        D3[XGBoost - CVD]
        D4[XGBoost - HT]
    end
    
    subgraph UI Layer
        H1[Prediction Type Selector]
        H2[Model Selector]
        H3[Input Form]
        H4[Prediction Display]
        H5[SHAP Visualizations]
    end
```

---

## Project Structure

```
CVD&HT_predictions/
│
├── data/
│   └── CVD&HT_DataSet.csv
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_preprocessing_and_feature_selection.ipynb
│   ├── 03_model_training_evaluation.ipynb
│   └── 04_shap_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── device_config.py          # GPU/CPU/MPS device selection
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── data_loader.py            # Load and initial validation
│   │   ├── target_derivation.py      # HT target variable creation
│   │   ├── missing_values.py         # Imputation strategies
│   │   └── outlier_treatment.py      # Outlier detection and handling
│   │
│   ├── feature_engineering/
│   │   ├── __init__.py
│   │   └── feature_selection.py      # Relief + LASSO combined
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── random_forest_trainer.py  # RF training for CVD & HT
│   │   ├── xgboost_trainer.py        # XGBoost training for CVD & HT
│   │   └── model_evaluator.py        # Evaluation metrics
│   │
│   ├── explainability/
│   │   ├── __init__.py
│   │   └── shap_analyzer.py          # SHAP plots generation
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── flask_app.py              # Flask API endpoints
│   │
│   └── ui/
│       ├── __init__.py
│       └── streamlit_app.py          # Streamlit UI
│
├── models/
│   ├── random_forest_cvd.pkl
│   ├── random_forest_ht.pkl
│   ├── xgboost_cvd.pkl
│   ├── xgboost_ht.pkl
│   └── feature_selector.pkl
│
├── best_models/
│   ├── best_cvd_model.pkl
│   ├── best_ht_model.pkl
│   └── model_comparison.json         # Performance metrics
│
├── outputs/
│   ├── plots/
│   │   ├── eda/                      # EDA visualizations
│   │   ├── outliers/                 # Boxplots
│   │   └── shap/                     # SHAP plots
│   │
│   └── reports/
│       ├── preprocessing_report.txt
│       ├── feature_selection_report.txt
│       └── model_evaluation_report.txt
│
├── requirements.txt
├── README.md
├── ARCHITECTURE.md
└── .gitignore
```

---

## Data Pipeline

### 1. Data Loading & Validation

**Input**: `CVD&HT_DataSet.csv`

**Columns**:
- `age` (days) → int
- `height` (cm) → int
- `weight` (kg) → float
- `gender` → categorical (1/2)
- `ap_hi` → systolic BP (int)
- `ap_lo` → diastolic BP (int)
- `cholesterol` → 1/2/3
- `gluc` → 1/2/3
- `smoke` → binary
- `alco` → binary
- `active` → binary
- `cardio` → binary (target for CVD)

### 2. Target Variable Derivation

**Hypertension (HT) Target**:
```python
HT = 1 if (ap_hi >= 140) OR (ap_lo >= 90) else 0
```

### 3. Data Preprocessing Steps

#### Missing Value Handling
- **Numerical features**: Impute with median
- **Categorical features**: Impute with mode
- Document imputation statistics

#### Outlier Detection & Treatment
- Generate boxplots for all numerical features
- Identify outliers using IQR method (Q1 - 1.5*IQR, Q3 + 1.5*IQR)
- Replace outliers with median values
- Save before/after comparison plots

### 4. Feature Selection

**Combined Relief + LASSO Approach**:

```mermaid
graph LR
    A[All Features] --> B[Relief Algorithm]
    B --> C[Top K Features by Relief]
    C --> D[LASSO Regression]
    D --> E[Final Feature Set]
    E --> F[Selected Features with Coefficients]
```

**Process**:
1. Apply Relief algorithm to rank features by relevance
2. Select top K features (K = configurable, default: 15)
3. Apply LASSO with cross-validation for final selection
4. Remove features with zero coefficients
5. Save feature selector for inference

---

## Model Training Architecture

### Training Strategy

Train 4 independent models:
1. **Random Forest - CVD** (Target: `cardio`)
2. **Random Forest - HT** (Target: `ht`)
3. **XGBoost - CVD** (Target: `cardio`)
4. **XGBoost - HT** (Target: `ht`)

### Model Configurations

#### Random Forest Classifier
```python
{
    'n_estimators': 200,
    'max_depth': 20,
    'min_samples_split': 10,
    'min_samples_leaf': 4,
    'max_features': 'sqrt',
    'random_state': 42,
    'n_jobs': -1,
    'class_weight': 'balanced'
}
```

#### XGBoost Classifier
```python
{
    'n_estimators': 200,
    'max_depth': 8,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'eval_metric': 'logloss',
    'tree_method': 'auto',  # Will use GPU if available
    'device': 'auto'        # From device_config
}
```

### Train-Test Split
- **Ratio**: 80% train, 20% test
- **Stratification**: Stratify by target variable
- **Random State**: 42 (for reproducibility)

---

## Model Evaluation

### Metrics (for all 4 models)

1. **Accuracy**: Overall correctness
2. **F1-Score**: Harmonic mean of precision and recall
3. **ROC-AUC**: Area under ROC curve

### Evaluation Output

```json
{
  "random_forest_cvd": {
    "accuracy": 0.xx,
    "f1_score": 0.xx,
    "roc_auc": 0.xx
  },
  "random_forest_ht": {
    "accuracy": 0.xx,
    "f1_score": 0.xx,
    "roc_auc": 0.xx
  },
  "xgboost_cvd": {
    "accuracy": 0.xx,
    "f1_score": 0.xx,
    "roc_auc": 0.xx
  },
  "xgboost_ht": {
    "accuracy": 0.xx,
    "f1_score": 0.xx,
    "roc_auc": 0.xx
  },
  "best_cvd": "model_name",
  "best_ht": "model_name"
}
```

### Best Model Selection
- Compare models based on weighted score: `0.4*Accuracy + 0.3*F1 + 0.3*ROC_AUC`
- Save best CVD model to `best_models/best_cvd_model.pkl`
- Save best HT model to `best_models/best_ht_model.pkl`
- Save comparison report to `best_models/model_comparison.json`

---

## SHAP Explainability

### SHAP Implementation

For each model:

1. **Initialize SHAP Explainer**:
   - TreeExplainer for RF and XGBoost
   - Use background data (100 samples)

2. **Generate SHAP Values**:
   - For entire test set
   - For individual predictions (on-demand)

3. **Visualizations**:

#### Summary Plot
- Global feature importance
- Shows distribution of SHAP values
- Save as PNG for each model

#### Force Plot
- Individual prediction explanation
- Shows contribution of each feature
- Generated on-demand for UI

### SHAP Storage
```
outputs/shap/
├── random_forest_cvd_summary.png
├── random_forest_ht_summary.png
├── xgboost_cvd_summary.png
└── xgboost_ht_summary.png
```

---

## Device Configuration Module

### `device_config.py` Specifications

**Purpose**: Automatically detect and configure optimal computational device

**Priority Order**:
1. NVIDIA GPU (CUDA)
2. Apple Silicon (MPS/Metal)
3. CPU (fallback)

**Implementation**:
```python
class DeviceConfig:
    """
    Detects and configures optimal device for ML operations
    """
    
    @staticmethod
    def get_device():
        """
        Returns: dict with device info
        {
            'type': 'cuda'/'mps'/'cpu',
            'device': device_object,
            'name': 'GPU Name'/'Apple Silicon'/'CPU',
            'xgboost_tree_method': 'gpu_hist'/'hist'/'auto'
        }
        """
    
    @staticmethod
    def configure_xgboost():
        """Configure XGBoost for optimal device"""
    
    @staticmethod
    def configure_tensorflow():
        """Configure TF/Keras for optimal device"""
```

**Usage**:
```python
from src.config.device_config import DeviceConfig

device_info = DeviceConfig.get_device()
print(f"Using: {device_info['name']}")

# In XGBoost
xgb_params['tree_method'] = device_info['xgboost_tree_method']
```

---

## Flask API Architecture

### Endpoints

#### 1. Health Check
```
GET /api/health
Response: {"status": "healthy", "device": "cuda/mps/cpu"}
```

#### 2. Predict CVD
```
POST /api/predict/cvd
Body: {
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
Response: {
    "prediction": 0 | 1,
    "probability": float,
    "risk_level": "Low" | "High",
    "model_used": str,
    "shap_values": array
}
```

#### 3. Predict HT
```
POST /api/predict/ht
Body: {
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
Response: {
    "prediction": 0 | 1,
    "probability": float,
    "risk_level": "Low" | "High",
    "model_used": str,
    "shap_values": array
}
```

#### 4. Get SHAP Plot
```
POST /api/shap/force_plot
Body: {
    "prediction_type": "cvd" | "ht",
    "model_type": "random_forest" | "xgboost" | "best",
    "shap_values": array,
    "features": dict
}
Response: {
    "plot_html": str  # HTML for force plot
}
```

---

## Streamlit UI Architecture

### UI Flow

```mermaid
graph TD
    A[Landing Page] --> B{Select Prediction Type}
    B -->|CVD| C[CVD Form]
    B -->|HT| D[HT Form]
    
    C --> E{Select Model}
    D --> E
    
    E -->|Random Forest| F[Load RF Model]
    E -->|XGBoost| G[Load XGB Model]
    E -->|Best Model| H[Load Best Model + Show Message]
    
    F --> I[Make Prediction]
    G --> I
    H --> I
    
    I --> J[Display Results]
    J --> K[Show Risk Level]
    J --> L[Show Probability]
    J --> M[Display Force Plot]
    J --> N[Display Summary Plot]
```

### UI Components

#### 1. Header Section
- Title: "CVD & HT Risk Prediction System"
- Subtitle with system info (device being used)

#### 2. Prediction Type Selector
```python
prediction_type = st.selectbox(
    "Select Prediction Type",
    ["Cardiovascular Disease (CVD)", "Hypertension (HT)"]
)
```

#### 3. Model Selector
```python
model_type = st.selectbox(
    "Select Model",
    ["Best Model", "Random Forest", "XGBoost"]
)
```

#### 4. Input Form (Dynamic based on prediction type)

**For CVD**:
- Age (days)
- Height (cm)
- Weight (kg)
- Gender (Male/Female → 1/2)
- Systolic BP (ap_hi)
- Diastolic BP (ap_lo)
- Cholesterol (Normal/Above Normal/Well Above Normal → 1/2/3)
- Glucose (Normal/Above Normal/Well Above Normal → 1/2/3)
- Smoking (Yes/No → 1/0)
- Alcohol (Yes/No → 1/0)
- Physical Activity (Yes/No → 1/0)

**For HT** (excludes ap_hi and ap_lo):
- Age (days)
- Height (cm)
- Weight (kg)
- Gender (Male/Female → 1/2)
- Cholesterol (Normal/Above Normal/Well Above Normal → 1/2/3)
- Glucose (Normal/Above Normal/Well Above Normal → 1/2/3)
- Smoking (Yes/No → 1/0)
- Alcohol (Yes/No → 1/0)
- Physical Activity (Yes/No → 1/0)

#### 5. Best Model Message
When "Best Model" is selected, display before prediction:
```
ℹ️ XGBoost is found to be the best model for CVD prediction
   (Accuracy: 0.XX, F1-Score: 0.XX, ROC-AUC: 0.XX)
```

#### 6. Results Display

```python
# Risk Assessment
st.metric(
    label="Risk Assessment",
    value="High Risk" if prediction == 1 else "Low Risk",
    delta=f"Confidence: {probability:.2%}"
)

# SHAP Force Plot
st.subheader("Individual Prediction Explanation")
st.pyplot(force_plot)

# SHAP Summary Plot
st.subheader("Overall Feature Importance")
st.image(summary_plot_path)
```

---

## Technical Stack

### Core Libraries

```
Python==3.9

# Data Processing
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0

# Machine Learning
xgboost==2.0.3
imbalanced-learn==0.11.0
skrebate==0.62  # For Relief algorithm

# Explainability
shap==0.43.0

# Visualization
matplotlib==3.7.2
seaborn==0.12.2
plotly==5.17.0

# API & UI
flask==3.0.0
flask-cors==4.0.0
streamlit==1.28.1

# Device Management
torch==2.1.0  # For device detection
```

### Optional Dependencies (based on device)
```
# For NVIDIA GPU
# cupy-cuda11x  # Match CUDA version

# For Apple Silicon
# tensorflow-metal==1.0.0
```

---

## Implementation Workflow

### Phase 1: Setup & Data Preprocessing
1. Create project structure
2. Implement `device_config.py`
3. Load dataset and validate
4. Derive HT target variable
5. Handle missing values
6. Detect and treat outliers
7. Generate EDA visualizations

### Phase 2: Feature Engineering
1. Implement Relief algorithm
2. Apply LASSO for final selection
3. Save feature selector
4. Generate feature importance plots

### Phase 3: Model Training
1. Split data (80/20)
2. Train Random Forest - CVD
3. Train Random Forest - HT
4. Train XGBoost - CVD
5. Train XGBoost - HT
6. Save all models

### Phase 4: Model Evaluation
1. Evaluate all 4 models
2. Calculate metrics (Accuracy, F1-Score, ROC-AUC)
3. Identify best models for CVD and HT
4. Copy best models to `best_models/` folder
5. Generate comparison report

### Phase 5: SHAP Explainability
1. Initialize SHAP explainers for all models
2. Generate summary plots for all models
3. Save summary plots to `outputs/shap/`
4. Test force plot generation

### Phase 6: API Development
1. Implement Flask endpoints
2. Add model loading logic
3. Implement prediction functions
4. Add SHAP visualization endpoints
5. Test API with Postman/curl

### Phase 7: UI Development
1. Create Streamlit app structure
2. Implement prediction type selector
3. Add model selector dropdown
4. Create dynamic input forms
5. Implement best model message display
6. Integrate SHAP visualizations
7. Add error handling and validation

### Phase 8: Testing & Documentation
1. Test complete pipeline end-to-end
2. Validate all predictions
3. Test SHAP visualizations
4. Create comprehensive README
5. Document API endpoints
6. Add usage examples

---

## Error Handling Strategy

### Data Validation
- Check for required columns in dataset
- Validate data types
- Handle extreme values
- Log data quality issues

### Model Loading
- Verify model file existence
- Handle corrupted model files
- Fallback to default models
- Clear error messages

### API Error Responses
```python
{
    "error": "Error message",
    "code": "ERROR_CODE",
    "details": "Detailed explanation"
}
```

### UI Error Handling
- Input validation with clear messages
- Graceful degradation if SHAP fails
- Loading indicators for long operations
- User-friendly error displays

---

## Performance Optimization

### Model Inference
- Load models once at startup
- Cache SHAP explainers
- Use batch prediction where possible
- Optimize device usage (GPU/MPS)

### UI Responsiveness
- Async prediction calls
- Progress indicators
- Cached static plots
- Lazy loading of visualizations

### Memory Management
- Clear unused SHAP values
- Limit background data size
- Periodic garbage collection
- Monitor memory usage

---

## Security Considerations

### Input Validation
- Sanitize all user inputs
- Validate feature ranges
- Prevent injection attacks
- Rate limiting for API

### Model Security
- Read-only model files
- Validate model signatures
- No direct file system access from UI
- Secure API endpoints

---

## Testing Strategy

### Unit Tests
```
tests/
├── test_preprocessing.py
├── test_feature_selection.py
├── test_models.py
├── test_api.py
└── test_device_config.py
```

### Integration Tests
- End-to-end prediction flow
- API + UI integration
- SHAP generation pipeline

### Validation Tests
- Model performance thresholds
- Prediction consistency
- SHAP value correctness

---

## Deployment Checklist

- [ ] All models trained and saved
- [ ] Best models identified and copied
- [ ] SHAP plots generated
- [ ] Flask API tested
- [ ] Streamlit UI functional
- [ ] requirements.txt complete
- [ ] README with setup instructions
- [ ] Error handling implemented
- [ ] Performance optimized
- [ ] Code documented
- [ ] Git repository initialized

---

## Future Enhancements

### Short-term
1. Add batch prediction via CSV upload
2. Implement model versioning
3. Add waterfall plots to SHAP visualizations
4. Create PDF report generation

### Medium-term
1. Add more ensemble methods (LightGBM, CatBoost)
2. Implement hyperparameter tuning with Optuna
3. Add feature engineering automation
4. Create REST API documentation (Swagger)

### Long-term
1. Deploy to cloud (AWS/GCP/Azure)
2. Add user authentication
3. Implement model monitoring and drift detection
4. Create mobile app interface
5. Add multi-language support

---

## References

### Medical Standards
- Hypertension Definition: Systolic ≥140 mmHg OR Diastolic ≥90 mmHg (JNC 7/8 Guidelines)
- CVD Risk Factors: Based on Framingham Risk Score principles

### Technical References
- SHAP: https://github.com/slundberg/shap
- XGBoost: https://xgboost.readthedocs.io/
- Scikit-learn: https://scikit-learn.org/
- Relief Algorithm: Kononenko, 1994

### Dataset
- Source: Kaggle - Cardiovascular Disease dataset by Svetlana Ulianova
- License: Public Domain
- Instances: ~70,000 records

---

## Contact & Support

For questions or issues:
1. Check README.md for common problems
2. Review this architecture document
3. Check inline code documentation
4. Raise issue in project repository

---

**Last Updated**: 2026-01-18  
**Version**: 1.0  
**Status**: Planning Phase Complete