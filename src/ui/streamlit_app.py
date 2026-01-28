"""
Streamlit UI for CVD & HT Risk Prediction

Interactive web interface for making predictions with updated dual-dataset approach.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import sys
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.device_config import DeviceConfig

# Try to import SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not available. Install with: pip install shap")

# Page configuration
st.set_page_config(
    page_title="CVD & HT Risk Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models_and_data():
    """Load all models, feature selectors, and configuration"""
    try:
        # Get device info
        device_info = DeviceConfig.get_device()
        
        # Load feature selectors
        feature_selectors = {
            'cvd': joblib.load('models/feature_selector_cvd.pkl'),
            'ht': joblib.load('models/feature_selector_ht.pkl')
        }
        
        # Load models
        models = {
            'random_forest_cvd': joblib.load('models/random_forest_cvd.pkl'),
            'random_forest_ht': joblib.load('models/random_forest_ht.pkl'),
            'xgboost_cvd': joblib.load('models/xgboost_cvd.pkl'),
            'xgboost_ht': joblib.load('models/xgboost_ht.pkl'),
        }
        
        # Load best models info
        with open('best_models/model_comparison.json', 'r') as f:
            comparison_data = json.load(f)
            best_models_info = comparison_data.get('best_models', {})
        
        # Load background data for SHAP (if available)
        shap_background = {}
        if SHAP_AVAILABLE:
            try:
                # Load small background datasets for SHAP
                if os.path.exists('outputs/X_cvd_selected.csv'):
                    X_cvd_full = pd.read_csv('outputs/X_cvd_selected.csv')
                    shap_background['cvd'] = X_cvd_full.sample(n=min(50, len(X_cvd_full)), random_state=42)
                
                if os.path.exists('outputs/X_ht_selected.csv'):
                    X_ht_full = pd.read_csv('outputs/X_ht_selected.csv')
                    shap_background['ht'] = X_ht_full.sample(n=min(50, len(X_ht_full)), random_state=42)
            except:
                shap_background = {}
        
        return device_info, feature_selectors, models, best_models_info, shap_background
    
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        st.info("Please run `python train_all_models.py` first to train the models.")
        st.stop()


def make_cvd_prediction(features, model_type, models, feature_selectors, best_models_info, shap_background):
    """Make CVD prediction with feature selection and SHAP"""
    try:
        # Determine which model to use
        if model_type == 'best':
            model_name = best_models_info['cvd']['model_name']
        elif model_type == 'random_forest':
            model_name = 'random_forest_cvd'
        else:
            model_name = 'xgboost_cvd'
        
        # Get model
        model_obj = models[model_name]
        if hasattr(model_obj, 'model'):
            model = model_obj.model
        else:
            model = model_obj
        
        # Create dataframe with features
        features['bmi'] = features['weight'] / ((features['height'] / 100) ** 2)
        
        df = pd.DataFrame([features])
        feature_order = ['age', 'height', 'weight', 'gender', 'ap_hi', 'ap_lo',
                        'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'bmi']
        X = df[feature_order]
        
        # Apply feature selection
        X_selected = feature_selectors['cvd'].transform(X)
        
        # Make prediction
        prediction = int(model.predict(X_selected)[0])
        probability = float(model.predict_proba(X_selected)[0][1])
        
        # Compute SHAP values for this prediction
        shap_values = None
        if SHAP_AVAILABLE and 'cvd' in shap_background:
            try:
                explainer = shap.TreeExplainer(model, shap_background['cvd'],
                                               feature_perturbation="interventional")
                shap_vals = explainer.shap_values(X_selected, check_additivity=False)
                if isinstance(shap_vals, list):
                    shap_values = shap_vals[1][0]  # Positive class, first sample
                else:
                    shap_values = shap_vals[0]
            except:
                shap_values = None
        
        return {
            'prediction': prediction,
            'probability': probability,
            'risk_level': 'High' if prediction == 1 else 'Low',
            'model_name': model_name,
            'features': X_selected,
            'shap_values': shap_values,
            'model': model
        }
    
    except Exception as e:
        st.error(f"CVD Prediction error: {str(e)}")
        return None


def make_ht_prediction(features, model_type, models, feature_selectors, best_models_info, shap_background):
    """Make HT prediction with feature selection and SHAP"""
    try:
        # Determine which model to use
        if model_type == 'best':
            model_name = best_models_info['ht']['model_name']
        elif model_type == 'random_forest':
            model_name = 'random_forest_ht'
        else:
            model_name = 'xgboost_ht'
        
        # Get model
        model_obj = models[model_name]
        if hasattr(model_obj, 'model'):
            model = model_obj.model
        else:
            model = model_obj
        
        # Create dataframe with HT features
        df = pd.DataFrame([features])
        
        feature_order = ['gender', 'age', 'smoke', 'BPMeds', 'diabetes',
                        'cholesterol', 'ap_hi', 'ap_lo', 'bmi',
                        'heartRate', 'glucose', 'cholesterol_cat', 'glucose_cat']
        X = df[feature_order]
        
        # Apply feature selection
        X_selected = feature_selectors['ht'].transform(X)
        
        # Make prediction
        prediction = int(model.predict(X_selected)[0])
        probability = float(model.predict_proba(X_selected)[0][1])
        
        # Compute SHAP values for this prediction
        shap_values = None
        if SHAP_AVAILABLE and 'ht' in shap_background:
            try:
                explainer = shap.TreeExplainer(model, shap_background['ht'],
                                               feature_perturbation="interventional")
                shap_vals = explainer.shap_values(X_selected, check_additivity=False)
                if isinstance(shap_vals, list):
                    shap_values = shap_vals[1][0]  # Positive class, first sample
                else:
                    shap_values = shap_vals[0]
            except:
                shap_values = None
        
        return {
            'prediction': prediction,
            'probability': probability,
            'risk_level': 'High' if prediction == 1 else 'Low',
            'model_name': model_name,
            'features': X_selected,
            'shap_values': shap_values,
            'model': model
        }
    
    except Exception as e:
        st.error(f"HT Prediction error: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None


def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<div class="main-header">🫀 CVD & HT Risk Prediction System</div>', unsafe_allow_html=True)
    
    # Load resources
    device_info, feature_selectors, models, best_models_info, shap_background = load_models_and_data()
    
    st.markdown(f'<div class="sub-header">Running on: {device_info["name"]} ({device_info["type"].upper()})</div>', 
               unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Prediction type selection
        prediction_type_display = st.selectbox(
            "Select Prediction Type",
            ["Cardiovascular Disease (CVD)", "Hypertension (HT)"],
            help="Choose the type of risk prediction"
        )
        prediction_type = 'cvd' if 'CVD' in prediction_type_display else 'ht'
        
        # Model selection
        model_type_display = st.selectbox(
            "Select Model",
            ["Best Model", "Random Forest", "XGBoost"],
            help="Choose which model to use for prediction"
        )
        
        if model_type_display == "Best Model":
            model_type = "best"
        elif model_type_display == "Random Forest":
            model_type = "random_forest"
        else:
            model_type = "xgboost"
        
        # Show best model info
        if model_type == "best":
            best_info = best_models_info[prediction_type]
            model_display_name = best_info['model_name'].replace('_', ' ').title()
            
            st.info(f"""
            **ℹ️ {model_display_name}**
            
            **Performance:**
            - Accuracy: {best_info['metrics']['accuracy']:.4f}
            - F1-Score: {best_info['metrics']['f1_score']:.4f}
            - ROC-AUC: {best_info['metrics']['roc_auc']:.4f}
            """)
        
        st.markdown("---")
        
        # Dataset info
        with st.expander("ℹ️ About"):
            if prediction_type == 'cvd':
                st.markdown("""
                **CVD Prediction**
                - Uses CVD&HT_DataSet.csv
                - 12 features including BP
                - Predicts cardiovascular disease risk
                """)
            else:
                st.markdown("""
                **HT Prediction**
                - Uses Hypertension-risk-model-main.csv
                - 13 features including BP, diabetes, medications
                - Predicts hypertension risk
                - NEW dedicated dataset with medical features!
                """)
    
    # Main content
    st.header("📝 Patient Information")
    
    # Create input form based on prediction type
    with st.form("prediction_form"):
        if prediction_type == 'cvd':
            # CVD Input Form
            st.subheader("CVD Risk Assessment")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age_years_cvd = st.number_input("Age (years)", min_value=18, max_value=100, value=50,
                                               help="Patient age in years (will be converted to days for model)")
                height = st.number_input("Height (cm)", min_value=100, max_value=250, value=170)
                weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=75.0, step=0.5)
            
            with col2:
                gender = st.selectbox("Gender", ["Female", "Male"])
                gender_code = 2 if gender == "Male" else 1
                
                cholesterol = st.selectbox("Cholesterol", ["Normal", "Above Normal", "Well Above Normal"])
                cholesterol_code = {"Normal": 1, "Above Normal": 2, "Well Above Normal": 3}[cholesterol]
                
                glucose = st.selectbox("Glucose", ["Normal", "Above Normal", "Well Above Normal"])
                glucose_code = {"Normal": 1, "Above Normal": 2, "Well Above Normal": 3}[glucose]
            
            with col3:
                ap_hi = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=200, value=120)
                ap_lo = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=140, value=80)
                
                smoke = st.checkbox("Smoking")
                alcohol = st.checkbox("Alcohol Intake")
                active = st.checkbox("Physical Activity")
            
            submitted = st.form_submit_button("🔍 Predict CVD Risk", use_container_width=True)
            
            if submitted:
                # Convert age from years to days for CVD model (backend conversion)
                age_days = int(age_years_cvd * 365.25)
                
                features = {
                    'age': age_days,  # Converted to days for model
                    'height': height,
                    'weight': weight,
                    'gender': gender_code,
                    'ap_hi': ap_hi,
                    'ap_lo': ap_lo,
                    'cholesterol': cholesterol_code,
                    'gluc': glucose_code,
                    'smoke': 1 if smoke else 0,
                    'alco': 1 if alcohol else 0,
                    'active': 1 if active else 0
                }
                
                with st.spinner("Making CVD prediction..."):
                    result = make_cvd_prediction(features, model_type, models, feature_selectors, best_models_info, shap_background)
        
        else:
            # HT Input Form (NEW - different features)
            st.subheader("Hypertension Risk Assessment")
            st.info("ℹ️ Using new dedicated HT dataset with enhanced medical features")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age_years = st.number_input("Age (years)", min_value=18, max_value=100, value=50)
                gender = st.selectbox("Gender", ["Female", "Male"])
                gender_code = 1 if gender == "Male" else 0
                
                bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
                heartRate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=150, value=75)
            
            with col2:
                cholesterol_cont = st.number_input("Total Cholesterol (mg/dL)", min_value=100, max_value=600, value=200)
                glucose_cont = st.number_input("Glucose (mg/dL)", min_value=40, max_value=400, value=85)
                
                ap_hi = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=250, value=120)
                ap_lo = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=150, value=80)
            
            with col3:
                smoke = st.checkbox("Currently Smoking")
                diabetes = st.checkbox("Has Diabetes")
                BPMeds = st.checkbox("On BP Medication")
            
            submitted = st.form_submit_button("🔍 Predict HT Risk", use_container_width=True)
            
            if submitted:
                # Categorize cholesterol and glucose
                if cholesterol_cont < 200:
                    cholesterol_cat = 1
                elif cholesterol_cont < 240:
                    cholesterol_cat = 2
                else:
                    cholesterol_cat = 3
                
                if glucose_cont < 100:
                    glucose_cat = 1
                elif glucose_cont < 125:
                    glucose_cat = 2
                else:
                    glucose_cat = 3
                
                features = {
                    'gender': gender_code,
                    'age': age_years,
                    'smoke': 1 if smoke else 0,
                    'BPMeds': 1 if BPMeds else 0,
                    'diabetes': 1 if diabetes else 0,
                    'cholesterol': cholesterol_cont,
                    'ap_hi': ap_hi,
                    'ap_lo': ap_lo,
                    'bmi': bmi,
                    'heartRate': heartRate,
                    'glucose': glucose_cont,
                    'cholesterol_cat': cholesterol_cat,
                    'glucose_cat': glucose_cat
                }
                
                with st.spinner("Making HT prediction..."):
                    result = make_ht_prediction(features, model_type, models, feature_selectors, best_models_info, shap_background)
    
    # Display results
    if submitted and result:
        st.success("✅ Prediction Complete!")
        
        # Display results
        st.header("📊 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            risk_color = "🔴" if result['risk_level'] == "High" else "🟢"
            st.metric(
                label="Risk Assessment",
                value=f"{risk_color} {result['risk_level']} Risk",
                delta=f"Confidence: {max(result['probability'], 1-result['probability']):.1%}"
            )
        
        with col2:
            st.metric(
                label="Risk Probability",
                value=f"{result['probability']:.1%}",
                help="Probability of high risk"
            )
        
        with col3:
            model_display = result['model_name'].replace('_', ' ').title()
            st.metric(
                label="Model Used",
                value=model_display
            )
        
        # Feature Explanation (SHAP)
        st.header("📈 Feature Explanation (SHAP)")
        
        if result.get('shap_values') is not None and SHAP_AVAILABLE:
            # Display SHAP values for this prediction
            shap_df = pd.DataFrame({
                'Feature': result['features'].columns,
                'SHAP Value': result['shap_values'],
                'Impact': ['Increases Risk' if x > 0 else 'Decreases Risk' for x in result['shap_values']]
            }).sort_values('SHAP Value', key=abs, ascending=False)
            
            # Create SHAP bar chart
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = ['#ff6b6b' if x > 0 else '#4ecdc4' for x in shap_df['SHAP Value']]
            ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors, alpha=0.8, edgecolor='black')
            ax.set_xlabel('SHAP Value (Impact on Prediction)', fontweight='bold', fontsize=12)
            ax.set_title('How Each Feature Affects This Prediction', fontweight='bold', fontsize=14)
            ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, (feat, val) in enumerate(zip(shap_df['Feature'], shap_df['SHAP Value'])):
                label = f'{val:.3f}'
                x_pos = val + (0.002 if val > 0 else -0.002)
                ax.text(x_pos, i, label, va='center', fontsize=9, fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            st.caption("🔴 Red bars **increase** risk | 🟢 Blue/teal bars **decrease** risk")
            st.caption("Larger absolute values = stronger impact on prediction")
            
            # Show SHAP value table
            with st.expander("📊 Detailed SHAP Values"):
                st.dataframe(shap_df, use_container_width=True, hide_index=True)
        
        else:
            # Fallback to model's built-in feature importance
            st.info("💡 Install SHAP library for detailed feature explanations: `pip install shap`")
            
            try:
                model = result.get('model')
                if model and hasattr(model, 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'Feature': result['features'].columns,
                        'Importance': model.feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.barh(importance_df['Feature'], importance_df['Importance'],
                           color='steelblue', alpha=0.7)
                    ax.set_xlabel('Feature Importance (Global)', fontweight='bold')
                    ax.set_title('Overall Feature Importance', fontweight='bold', fontsize=14)
                    ax.grid(axis='x', alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                    st.caption("Note: This shows global importance, not prediction-specific impact")
            except Exception as e:
                st.warning("Feature explanation not available")
        
        # Input summary
        with st.expander("📋 Input Summary"):
            if prediction_type == 'cvd':
                summary_data = {
                    'Age (years)': age_years_cvd,
                    'Height (cm)': height,
                    'Weight (kg)': weight,
                    'BMI': features['bmi'],
                    'Gender': gender,
                    'Systolic BP': ap_hi,
                    'Diastolic BP': ap_lo,
                    'Cholesterol': cholesterol,
                    'Glucose': glucose,
                    'Smoking': 'Yes' if smoke else 'No',
                    'Alcohol': 'Yes' if alcohol else 'No',
                    'Physical Activity': 'Yes' if active else 'No'
                }
            else:
                summary_data = {
                    'Age (years)': age_years,
                    'Gender': gender,
                    'BMI': bmi,
                    'Heart Rate': heartRate,
                    'Systolic BP': ap_hi,
                    'Diastolic BP': ap_lo,
                    'Cholesterol (mg/dL)': cholesterol_cont,
                    'Glucose (mg/dL)': glucose_cont,
                    'Currently Smoking': 'Yes' if smoke else 'No',
                    'Has Diabetes': 'Yes' if diabetes else 'No',
                    'On BP Medication': 'Yes' if BPMeds else 'No'
                }
            
            summary_df = pd.DataFrame([summary_data]).T
            summary_df.columns = ['Value']
            st.dataframe(summary_df, use_container_width=True)
        
        # Recommendations
        st.header("💡 Health Recommendations")
        
        if result['risk_level'] == 'High':
            st.warning("""
            **⚠️ High Risk Detected**
            
            Please consult with a healthcare professional for:
            - Comprehensive cardiovascular assessment
            - Blood pressure monitoring
            - Lifestyle modification recommendations
            - Possible medication adjustment
            
            This is a screening tool only - not a medical diagnosis.
            """)
        else:
            st.success("""
            **✅ Low Risk**
            
            Maintain healthy habits:
            - Regular physical activity
            - Balanced diet
            - Stress management
            - Regular health check-ups
            
            Continue monitoring your health regularly.
            """)


if __name__ == "__main__":
    main()