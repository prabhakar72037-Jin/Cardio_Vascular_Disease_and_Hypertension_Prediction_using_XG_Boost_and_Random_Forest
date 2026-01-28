# CVD & HT Risk Prediction System

A comprehensive machine learning system for predicting Cardiovascular Disease (CVD) and Hypertension (HT) risk using ensemble methods with SHAP-based explainability.

## 🎯 Project Overview

This system implements an end-to-end ML pipeline that:
- Predicts CVD and HT risk (High/Low classification)
- Uses Random Forest and XGBoost classifiers
- Provides model explainability through SHAP visualizations
- Offers both API and interactive UI interfaces
- Automatically optimizes for available hardware (GPU/MPS/CPU)

## 🏗️ System Architecture

```
┌─────────────┐
│   Dataset   │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  Preprocessing  │
│  - Missing vals │
│  - Outliers     │
│  - HT derivation│
└──────┬──────────┘
       │
       ▼
┌──────────────────┐
│ Feature Selection│
│ Relief + LASSO   │
└──────┬───────────┘
       │
       ▼
┌──────────────────────┐
│   Model Training     │
│ - RF-CVD   - XGB-CVD │
│ - RF-HT    - XGB-HT  │
└──────┬───────────────┘
       │
       ▼
┌──────────────────┐
│  Best Model      │
│  Selection       │
└──────┬───────────┘
       │
       ▼
┌──────────────────────┐
│  Deployment          │
│ - Flask API          │
│ - Streamlit UI       │
│ - SHAP Explainability│
└──────────────────────┘
```

## 📋 Features

### ✅ Data Processing
- Automated HT target variable derivation (Systolic ≥140 OR Diastolic ≥90)
- Intelligent missing value imputation (median/mode)
- Outlier detection and treatment using IQR method
- Comprehensive EDA with visualizations

### ✅ Feature Engineering
- Combined Relief + LASSO feature selection
- Robust feature ranking and selection
- Feature importance analysis

### ✅ Model Training
- 4 distinct models:
  - Random Forest - CVD Prediction
  - Random Forest - HT Prediction
  - XGBoost - CVD Prediction
  - XGBoost - HT Prediction
- Automatic best model identification
- Stratified train-test split (80/20)

### ✅ Model Evaluation
- Comprehensive metrics: Accuracy, F1-Score, ROC-AUC
- Model comparison and ranking
- Performance visualization

### ✅ Explainability (XAI)
- SHAP Force Plots (individual predictions)
- SHAP Summary Plots (global feature importance)
- Interactive visualizations in UI

### ✅ Deployment
- RESTful Flask API for predictions
- Interactive Streamlit UI
- Device-optimized inference (GPU/MPS/CPU)

## 📁 Project Structure

```
CVD&HT_predictions/
├── data/
│   └── CVD&HT_DataSet.csv           # Kaggle dataset
├── src/
│   ├── config/
│   │   └── device_config.py         # Hardware optimization
│   ├── preprocessing/
│   │   ├── data_loader.py
│   │   ├── target_derivation.py
│   │   ├── missing_values.py
│   │   └── outlier_treatment.py
│   ├── feature_engineering/
│   │   └── feature_selection.py
│   ├── models/
│   │   ├── random_forest_trainer.py
│   │   ├── xgboost_trainer.py
│   │   └── model_evaluator.py
│   ├── explainability/
│   │   └── shap_analyzer.py
│   ├── api/
│   │   └── flask_app.py             # Flask API
│   └── ui/
│       └── streamlit_app.py         # Streamlit UI
├── models/                          # Trained models
├── best_models/                     # Best performing models
├── outputs/
│   ├── plots/                       # Visualizations
│   └── reports/                     # Analysis reports
├── notebooks/                       # Jupyter notebooks
├── requirements.txt
├── README.md
└── ARCHITECTURE.md                  # Detailed architecture
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip package manager
- (Optional) CUDA-enabled GPU or Apple Silicon

### Installation

1. **Clone the repository**
```bash
cd /Users/prabhakar.nayak/Desktop/CVD&HT_predictions
```

2. **Create virtual environment**
```bash
python3.9 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Verify dataset**
```bash
ls data/CVD&HT_DataSet.csv
```

### Training the Models

Run the complete training pipeline:

```bash
# Option 1: Using Jupyter notebooks (recommended for exploration)
jupyter notebook notebooks/01_exploratory_data_analysis.ipynb

# Option 2: Using Python scripts (for production)
python -m src.preprocessing.data_loader
python -m src.preprocessing.target_derivation
python -m src.preprocessing.missing_values
python -m src.preprocessing.outlier_treatment
python -m src.feature_engineering.feature_selection
python -m src.models.random_forest_trainer
python -m src.models.xgboost_trainer
python -m src.models.model_evaluator
```

### Running the Application

#### Option 1: Streamlit UI (Recommended)

```bash
streamlit run src/ui/streamlit_app.py
```

Access the UI at: `http://localhost:8501`

#### Option 2: Flask API

```bash
python -m src.api.flask_app
```

API available at: `http://localhost:5000`

Test with curl:
```bash
curl -X POST http://localhost:5000/api/predict/cvd \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "best",
    "features": {
      "age": 18000,
      "height": 170,
      "weight": 75.0,
      "gender": 1,
      "ap_hi": 120,
      "ap_lo": 80,
      "cholesterol": 1,
      "gluc": 1,
      "smoke": 0,
      "alco": 0,
      "active": 1
    }
  }'
```

## 📊 Dataset Information

**Source**: Kaggle - Cardiovascular Disease dataset by Svetlana Ulianova

**Features**:
| Feature | Type | Description | Values |
|---------|------|-------------|--------|
| age | int | Age in days | Integer |
| height | int | Height in cm | Integer |
| weight | float | Weight in kg | Float |
| gender | categorical | Gender | 1: Female, 2: Male |
| ap_hi | int | Systolic BP | Integer |
| ap_lo | int | Diastolic BP | Integer |
| cholesterol | categorical | Cholesterol level | 1: Normal, 2: Above, 3: Well above |
| gluc | categorical | Glucose level | 1: Normal, 2: Above, 3: Well above |
| smoke | binary | Smoking status | 0: No, 1: Yes |
| alco | binary | Alcohol intake | 0: No, 1: Yes |
| active | binary | Physical activity | 0: No, 1: Yes |
| cardio | binary | CVD presence | 0: No, 1: Yes (TARGET) |

**Derived Target**:
- **HT (Hypertension)**: Calculated as `(ap_hi >= 140) OR (ap_lo >= 90)`

## 🎮 Using the Streamlit UI

### Step 1: Select Prediction Type
Choose between:
- Cardiovascular Disease (CVD)
- Hypertension (HT)

### Step 2: Select Model
- **Best Model**: Automatically uses the highest-performing model
- **Random Forest**: Uses Random Forest classifier
- **XGBoost**: Uses XGBoost classifier

### Step 3: Input Patient Data
Fill in the required patient information:
- For CVD: All features including blood pressure
- For HT: All features except blood pressure (used to derive target)

### Step 4: View Results
The system displays:
1. **Risk Assessment**: High/Low risk classification
2. **Confidence Score**: Prediction probability
3. **SHAP Force Plot**: Individual prediction explanation
4. **SHAP Summary Plot**: Overall feature importance

## 🔧 Configuration

### Device Configuration

The system automatically detects and uses the best available device:

1. **NVIDIA GPU (CUDA)**: Highest priority
2. **Apple Silicon (MPS)**: For M1/M2/M3 Macs
3. **CPU**: Fallback option

Configuration is handled automatically by [`device_config.py`](src/config/device_config.py).

### Model Hyperparameters

Edit model configurations in:
- Random Forest: [`random_forest_trainer.py`](src/models/random_forest_trainer.py)
- XGBoost: [`xgboost_trainer.py`](src/models/xgboost_trainer.py)

## 📈 Model Performance

Expected performance metrics:

| Model | Target | Accuracy | F1-Score | ROC-AUC |
|-------|--------|----------|----------|---------|
| Random Forest | CVD | ~0.72 | ~0.71 | ~0.78 |
| Random Forest | HT | ~0.70 | ~0.68 | ~0.76 |
| XGBoost | CVD | ~0.73 | ~0.72 | ~0.80 |
| XGBoost | HT | ~0.71 | ~0.69 | ~0.77 |

*Note: Actual values may vary based on data preprocessing and hyperparameters*

## 🔍 API Endpoints

### Health Check
```
GET /api/health
```

### CVD Prediction
```
POST /api/predict/cvd
Body: {
  "model_type": "best" | "random_forest" | "xgboost",
  "features": { ... }
}
```

### HT Prediction
```
POST /api/predict/ht
Body: {
  "model_type": "best" | "random_forest" | "xgboost",
  "features": { ... }
}
```

### SHAP Force Plot
```
POST /api/shap/force_plot
Body: {
  "prediction_type": "cvd" | "ht",
  "model_type": "best" | "random_forest" | "xgboost",
  "shap_values": [...],
  "features": { ... }
}
```

## 🧪 Testing

Run unit tests:
```bash
pytest tests/
```

Run specific test:
```bash
pytest tests/test_preprocessing.py
```

## 📝 Notebooks

Jupyter notebooks for exploration and analysis:

1. **01_exploratory_data_analysis.ipynb**: Data exploration and visualization
2. **02_preprocessing_and_feature_selection.ipynb**: Data cleaning and feature engineering
3. **03_model_training_evaluation.ipynb**: Model training and evaluation
4. **04_shap_analysis.ipynb**: SHAP analysis and visualization

## 🛠️ Development

### Adding New Features

1. Create feature engineering function in [`feature_selection.py`](src/feature_engineering/feature_selection.py)
2. Update preprocessing pipeline
3. Retrain models
4. Update documentation

### Adding New Models

1. Create trainer in [`src/models/`](src/models/)
2. Add to model evaluator
3. Update API and UI
4. Document performance

## 🐛 Troubleshooting

### Common Issues

**Issue**: Models not loading
```bash
# Solution: Retrain models
python -m src.models.random_forest_trainer
python -m src.models.xgboost_trainer
```

**Issue**: SHAP plots not displaying
```bash
# Solution: Install additional dependencies
pip install shap matplotlib --upgrade
```

**Issue**: GPU not detected
```bash
# Solution: Check PyTorch installation
python -c "import torch; print(torch.cuda.is_available())"
```

## 📚 References

- [SHAP Documentation](https://shap.readthedocs.io/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [JNC 7/8 Hypertension Guidelines](https://www.nhlbi.nih.gov/health-topics/high-blood-pressure)

## 📄 License

This project is for educational and research purposes.

## 👥 Contributors

- Prabhakar Nayak

## 🔮 Future Enhancements

- [ ] Batch prediction via CSV upload
- [ ] Model versioning with MLflow
- [ ] Additional SHAP visualizations (waterfall, dependence plots)
- [ ] Hyperparameter tuning with Optuna
- [ ] Docker containerization
- [ ] Cloud deployment (AWS/GCP/Azure)
- [ ] REST API documentation with Swagger
- [ ] Model monitoring and drift detection

## 📧 Support

For issues, questions, or contributions:
1. Check this README
2. Review [`ARCHITECTURE.md`](ARCHITECTURE.md)
3. Check inline code documentation
4. Open an issue in the repository

---

**Last Updated**: 2026-01-18  
**Version**: 1.0  
**Status**: Ready for Implementation