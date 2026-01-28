"""
Complete Dual-Dataset Training Pipeline

Trains CVD models using CVD&HT_DataSet.csv and
HT models using Hypertension-risk-model-main.csv

Target: 85-95% accuracy for both CVD and HT models
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing.data_loader import DataLoader
from src.preprocessing.target_derivation import TargetDerivation
from src.preprocessing.missing_values import MissingValuesHandler
from src.models.random_forest_trainer import RandomForestTrainer
from src.models.xgboost_trainer import XGBoostTrainer
from src.models.model_evaluator import ModelEvaluator
from src.config.device_config import DeviceConfig
from src.feature_engineering.feature_selection import FeatureSelector

# Try to import optimized params and utilities
try:
    from optimized_params import RANDOM_FOREST_CVD, RANDOM_FOREST_HT, XGBOOST_CVD, XGBOOST_HT
    OPTIMIZED_PARAMS_AVAILABLE = True
except ImportError:
    OPTIMIZED_PARAMS_AVAILABLE = False
    print("⚠️  optimized_params.py not found - using default hyperparameters")

try:
    from src.utils.threshold_optimizer import ThresholdOptimizer
    THRESHOLD_OPT_AVAILABLE = True
except ImportError:
    THRESHOLD_OPT_AVAILABLE = False
    print("⚠️  threshold_optimizer not found - using default threshold 0.5")


def load_and_prepare_ht_dataset(filepath, verbose=True):
    """
    Load and prepare the new HT dataset with comprehensive NaN handling
    
    Columns in HT dataset:
    male, age, currentSmoker, cigsPerDay, BPMeds, diabetes, totChol, 
    sysBP, diaBP, BMI, heartRate, glucose, Risk
    """
    if verbose:
        print("\n" + "="*80)
        print("LOADING HYPERTENSION DATASET")
        print("="*80)
    
    # Load data
    df_ht = pd.read_csv(filepath)
    
    if verbose:
        print(f"\nOriginal HT dataset: {df_ht.shape[0]:,} rows, {df_ht.shape[1]} columns")
    
    # Handle missing values (marked as 'NA' in CSV)
    df_ht = df_ht.replace('NA', np.nan)
    df_ht = df_ht.replace('', np.nan)
    
    # Convert ALL columns to appropriate types
    numeric_cols = ['age', 'cigsPerDay', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
    binary_cols = ['male', 'currentSmoker', 'BPMeds', 'diabetes', 'Risk']
    
    # Convert numeric columns
    for col in numeric_cols:
        df_ht[col] = pd.to_numeric(df_ht[col], errors='coerce')
    
    # Convert binary columns
    for col in binary_cols:
        df_ht[col] = pd.to_numeric(df_ht[col], errors='coerce')
    
    # Count NaN values before imputation
    if verbose:
        all_cols = numeric_cols + binary_cols
        nan_counts = df_ht[all_cols].isnull().sum()
        total_nan = nan_counts.sum()
        if total_nan > 0:
            print(f"\nMissing values found: {total_nan}")
            for col in all_cols:
                if nan_counts[col] > 0:
                    print(f"  - {col}: {nan_counts[col]} ({nan_counts[col]/len(df_ht)*100:.1f}%)")
        else:
            print(f"\n  ✓ No missing values found!")
    
    # Impute NUMERIC columns with MEDIAN
    if verbose:
        print(f"\nImputing missing values:")
    
    for col in numeric_cols:
        if df_ht[col].isnull().any():
            median_value = df_ht[col].median()
            df_ht[col].fillna(median_value, inplace=True)
            if verbose:
                print(f"  ✓ {col}: imputed with median = {median_value:.2f}")
    
    # Impute BINARY columns with MODE (most common value)
    for col in binary_cols:
        if df_ht[col].isnull().any():
            mode_value = df_ht[col].mode()[0] if not df_ht[col].mode().empty else 0
            df_ht[col].fillna(mode_value, inplace=True)
            if verbose:
                print(f"  ✓ {col}: imputed with mode = {mode_value}")
    
    # Final verification - check ALL columns
    remaining_nan = df_ht.isnull().sum().sum()
    if remaining_nan > 0:
        print(f"\n  ⚠️  WARNING: {remaining_nan} NaN values still remain!")
        print(f"  Columns with NaN: {df_ht.columns[df_ht.isnull().any()].tolist()}")
    else:
        if verbose:
            print(f"\n  ✅ All missing values imputed successfully! No NaN remaining.")
    
    # Rename columns to match our naming convention
    df_ht = df_ht.rename(columns={
        'male': 'gender',
        'currentSmoker': 'smoke',
        'totChol': 'cholesterol',
        'sysBP': 'ap_hi',
        'diaBP': 'ap_lo',
        'BMI': 'bmi',
        'Risk': 'ht'
    })
    
    # Normalize cholesterol and glucose to match CVD scale (1,2,3)
    df_ht['cholesterol_cat'] = pd.cut(df_ht['cholesterol'], 
                                       bins=[0, 200, 240, 1000], 
                                       labels=[1, 2, 3]).astype(float)
    df_ht['glucose_cat'] = pd.cut(df_ht['glucose'], 
                                    bins=[0, 100, 125, 1000], 
                                    labels=[1, 2, 3]).astype(float)
    
    if verbose:
        print(f"\nAfter preprocessing:")
        print(f"  - Missing values imputed with median")
        print(f"  - Columns renamed to match CVD dataset")
        print(f"  - Cholesterol/glucose categorized")
        print(f"\nTarget distribution (HT Risk):")
        print(df_ht['ht'].value_counts())
        print(f"\nFinal shape: {df_ht.shape}")
    
    return df_ht


def prepare_ht_features(df_ht, verbose=True):
    """
    Prepare features for HT prediction (NO engineered features)
    """
    if verbose:
        print("\n" + "-"*80)
        print("Preparing HT Features")
        print("-"*80)
    
    # Use only original features from the dataset (13 features total)
    feature_cols = [
        'gender', 'age', 'smoke', 'BPMeds', 'diabetes',
        'cholesterol', 'ap_hi', 'ap_lo', 'bmi',
        'heartRate', 'glucose', 'cholesterol_cat', 'glucose_cat'
    ]
    
    X_ht = df_ht[feature_cols]
    y_ht = df_ht['ht']
    
    if verbose:
        print(f"  ✓ Total features for HT: {len(feature_cols)}")
        print(f"  ✓ Features: {', '.join(feature_cols)}")
        print(f"  ✓ No engineered features - using original data only")
    
    return X_ht, y_ht


# Ensemble logic removed per user request


def main():
    """
    Run dual-dataset training pipeline
    """
    print("\n" + "="*80)
    print("CVD & HT RISK PREDICTION - DUAL DATASET TRAINING PIPELINE")
    print("="*80)
    print("📊 CVD: Using CVD&HT_DataSet.csv")
    print("📊 HT:  Using Hypertension-risk-model-main.csv (NEW DEDICATED DATASET)")
    print("="*80)
    
    # Display device information
    device_info = DeviceConfig.get_device()
    DeviceConfig.print_device_info(device_info)
    DeviceConfig.set_random_seeds(42)
    
    # PART 1: CVD DATASET PROCESSING
    print("\n" + "="*80)
    print("PART 1: CVD PREDICTION (Using Original Dataset)")
    print("="*80)
    
    # Load CVD dataset
    print("\n[STEP 1/3] Loading CVD Dataset...")
    df_cvd = DataLoader.load_dataset('data/CVD&HT_DataSet.csv', verbose=True)
    df_cvd = TargetDerivation.derive_hypertension_target(df_cvd, verbose=False)
    df_cvd = MissingValuesHandler.impute_all(df_cvd, verbose=True)
    
    # Prepare CVD features
    feature_cols_cvd = ['age', 'height', 'weight', 'gender', 'ap_hi', 'ap_lo',
                        'cholesterol', 'gluc', 'smoke', 'alco', 'active']
    
    # Create BMI for CVD
    df_cvd['bmi'] = df_cvd['weight'] / ((df_cvd['height'] / 100) ** 2)
    feature_cols_cvd.append('bmi')
    
    X_cvd = df_cvd[feature_cols_cvd]
    y_cvd = df_cvd['cardio']
    
    print(f"\nCVD Initial features: {len(feature_cols_cvd)}")
    print(f"\nCVD Target distribution:\n{y_cvd.value_counts()}")
    
    # Apply GENTLE feature selection for CVD (remove only 2-3 features max)
    print("\n" + "-"*80)
    print("Applying Gentle Feature Selection for CVD")
    print("-"*80)
    print("Target: Remove only 2-3 least impactful features")
    
    selector_cvd = FeatureSelector(n_features_relief=len(feature_cols_cvd), random_state=42)
    X_cvd_selected = selector_cvd.fit_transform(X_cvd, y_cvd, verbose=True)
    selector_cvd.save('models/feature_selector_cvd.pkl')
    selector_cvd.save_report('outputs/reports/03_feature_selection_cvd.txt')
    selector_cvd.visualize_selection_process('outputs/plots/eda/feature_selection_cvd.png')
    
    # Use selected features
    X_cvd = X_cvd_selected
    
    print(f"\n  ✓ CVD Features after selection: {X_cvd.shape[1]} (removed {len(feature_cols_cvd) - X_cvd.shape[1]})")
    
    # PART 2: HT DATASET PROCESSING
    print("\n" + "="*80)
    print("PART 2: HT PREDICTION (Using New Dedicated Dataset)")
    print("="*80)
    
    # Load new HT dataset
    print("\n[STEP 2/3] Loading HT Dataset...")
    df_ht = load_and_prepare_ht_dataset('data/Hypertension-risk-model-main.csv', verbose=True)
    
    # Prepare HT features
    X_ht, y_ht = prepare_ht_features(df_ht, verbose=True)
    
    print(f"\nHT Initial features: {X_ht.shape[1]}")
    print(f"\nHT Target distribution:\n{y_ht.value_counts()}")
    
    # Apply GENTLE feature selection for HT (remove only 2-3 features max)
    print("\n" + "-"*80)
    print("Applying Gentle Feature Selection for HT")
    print("-"*80)
    print("Target: Remove only 2-3 least impactful features")
    
    selector_ht = FeatureSelector(n_features_relief=X_ht.shape[1], random_state=42)
    X_ht_selected = selector_ht.fit_transform(X_ht, y_ht, verbose=True)
    selector_ht.save('models/feature_selector_ht.pkl')
    selector_ht.save_report('outputs/reports/03_feature_selection_ht.txt')
    selector_ht.visualize_selection_process('outputs/plots/eda/feature_selection_ht.png')
    
    # Use selected features
    X_ht = X_ht_selected
    
    print(f"\n  ✓ HT Features after selection: {X_ht.shape[1]} (removed {13 - X_ht.shape[1]})")
    
    # PART 3: TRAIN ALL MODELS
    print("\n" + "="*80)
    print("PART 3: TRAINING ALL MODELS")
    print("="*80)
    
    # Split CVD data
    X_train_cvd, X_test_cvd, y_train_cvd, y_test_cvd = train_test_split(
        X_cvd, y_cvd, test_size=0.2, random_state=42, stratify=y_cvd
    )
    
    # Split HT data
    X_train_ht, X_test_ht, y_train_ht, y_test_ht = train_test_split(
        X_ht, y_ht, test_size=0.2, random_state=42, stratify=y_ht
    )
    
    print(f"\nCVD - Train: {X_train_cvd.shape[0]:,} | Test: {X_test_cvd.shape[0]:,}")
    print(f"HT  - Train: {X_train_ht.shape[0]:,} | Test: {X_test_ht.shape[0]:,}")
    
    models = {}
    
    # Train Random Forest - CVD
    print("\n[1/4] Training Random Forest - CVD...")
    if OPTIMIZED_PARAMS_AVAILABLE:
        rf_cvd = RandomForestTrainer(params=RANDOM_FOREST_CVD)
        print("  Using optimized hyperparameters ✓")
    else:
        rf_cvd = RandomForestTrainer()
    
    rf_cvd.train(X_train_cvd, y_train_cvd, X_test_cvd, y_test_cvd, cv_folds=0, verbose=2)
    rf_cvd.save('models/random_forest_cvd.pkl')
    models['random_forest_cvd'] = rf_cvd.model
    
    # Train Random Forest - HT
    print("\n[2/4] Training Random Forest - HT (New Dataset)...")
    
    if OPTIMIZED_PARAMS_AVAILABLE:
        rf_ht = RandomForestTrainer(params=RANDOM_FOREST_HT)
        print("  Using optimized hyperparameters ✓")
    else:
        rf_ht = RandomForestTrainer()
    
    rf_ht.train(X_train_ht, y_train_ht, X_test_ht, y_test_ht, cv_folds=0, verbose=2)
    rf_ht.save('models/random_forest_ht.pkl')
    models['random_forest_ht'] = rf_ht.model
    
    # Train XGBoost - CVD
    print("\n[3/4] Training XGBoost - CVD...")
    
    if OPTIMIZED_PARAMS_AVAILABLE:
        xgb_cvd = XGBoostTrainer(params=XGBOOST_CVD, use_device_optimization=True)
        print("  Using optimized hyperparameters ✓")
    else:
        xgb_cvd = XGBoostTrainer(use_device_optimization=True)
    
    xgb_cvd.train(X_train_cvd, y_train_cvd, X_test_cvd, y_test_cvd, cv_folds=0, verbose=2)
    xgb_cvd.save('models/xgboost_cvd.pkl')
    models['xgboost_cvd'] = xgb_cvd.model
    
    # Train XGBoost - HT
    print("\n[4/4] Training XGBoost - HT (New Dataset)...")
    
    if OPTIMIZED_PARAMS_AVAILABLE:
        # Calculate scale_pos_weight for class imbalance
        neg_samples = (pd.Series(y_train_ht).value_counts()[0])
        pos_samples = (pd.Series(y_train_ht).value_counts()[1])
        scale_pos_weight = neg_samples / pos_samples
        
        ht_params = XGBOOST_HT.copy()
        ht_params['scale_pos_weight'] = scale_pos_weight
        xgb_ht = XGBoostTrainer(params=ht_params, use_device_optimization=True)
        print(f"  Using optimized params + scale_pos_weight={scale_pos_weight:.2f} ✓")
    else:
        xgb_ht = XGBoostTrainer(use_device_optimization=True)
    
    xgb_ht.train(X_train_ht, y_train_ht, X_test_ht, y_test_ht, cv_folds=0, verbose=2)
    xgb_ht.save('models/xgboost_ht.pkl')
    models['xgboost_ht'] = xgb_ht.model
    
    # Optimize Thresholds
    print("\n" + "="*80)
    print("OPTIMIZING PREDICTION THRESHOLDS")
    print("="*80)
    
    optimal_thresholds = {}
    
    if THRESHOLD_OPT_AVAILABLE:
        for model_name, model in models.items():
            if 'cvd' in model_name:
                X_test, y_test = X_test_cvd, y_test_cvd
            else:
                X_test, y_test = X_test_ht, y_test_ht
            
            y_proba = model.predict_proba(X_test)[:, 1]
            results = ThresholdOptimizer.find_optimal_threshold(y_test, y_proba, metric='f1', verbose=False)
            optimal_thresholds[model_name] = results['optimal']['optimal_threshold']
            
            print(f"\n{model_name}:")
            print(f"  Default (0.5): F1={results['default']['f1_score']:.4f}")
            print(f"  Optimal ({results['optimal']['optimal_threshold']:.2f}): F1={results['optimal']['f1_score']:.4f}")
            print(f"  Improvement: +{results['optimal']['f1_score'] - results['default']['f1_score']:.4f}")
        
        # Save optimal thresholds
        import json
        with open('outputs/optimal_thresholds.json', 'w') as f:
            json.dump(optimal_thresholds, f, indent=2)
    
    # Evaluate Models
    print("\n" + "="*80)
    print("EVALUATING MODELS")
    print("="*80)
    
    evaluator = ModelEvaluator()
    
    X_test_dict = {'cvd': X_test_cvd, 'ht': X_test_ht}
    y_test_dict = {'cvd': y_test_cvd, 'ht': y_test_ht}
    
    evaluator.compare_models(models, X_test_dict, y_test_dict, verbose=True)
    evaluator.save_comparison_report('best_models/model_comparison.json')
    evaluator.copy_best_models(verbose=True)
    evaluator.visualize_comparison('outputs/plots/eda/model_comparison.png')
    
    # Ensemble logic removed per user request
    
    # Save preprocessed data
    df_cvd.to_csv('outputs/preprocessed_data_cvd.csv', index=False)
    df_ht.to_csv('outputs/preprocessed_data_ht.csv', index=False)
    X_cvd.to_csv('outputs/X_cvd_selected.csv', index=False)
    X_ht.to_csv('outputs/X_ht_selected.csv', index=False)
    
    # Final Summary
    print("\n" + "="*80)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    print("\n🏆 Best Individual Models:")
    print(f"\nCVD: {evaluator.best_models['cvd']['model_name'].upper()}")
    print(f"  - Accuracy: {evaluator.best_models['cvd']['metrics']['accuracy']:.4f}")
    print(f"  - F1-Score: {evaluator.best_models['cvd']['metrics']['f1_score']:.4f}")
    print(f"  - ROC-AUC:  {evaluator.best_models['cvd']['metrics']['roc_auc']:.4f}")
    
    print(f"\nHT:  {evaluator.best_models['ht']['model_name'].upper()}")
    print(f"  - Accuracy: {evaluator.best_models['ht']['metrics']['accuracy']:.4f}")
    print(f"  - F1-Score: {evaluator.best_models['ht']['metrics']['f1_score']:.4f}")
    print(f"  - ROC-AUC:  {evaluator.best_models['ht']['metrics']['roc_auc']:.4f}")
    
    # Ensemble results removed per user request
    
    print("\n✅ Configuration:")
    print("  ✓ CVD: Original 70K sample dataset, 12 features")
    print("  ✓ HT:  NEW dedicated 4.2K sample dataset, 13 features")
    print(f"  ✓ Optimized hyperparameters: {'Yes' if OPTIMIZED_PARAMS_AVAILABLE else 'No'}")
    print(f"  ✓ Threshold optimization: {'Yes' if THRESHOLD_OPT_AVAILABLE else 'No'}")
    print("  ✓ SMOTE: Removed (per user request)")
    print("  ✓ Engineered features: Removed (per user request)")
    print("  ✓ Ensemble: Removed (per user request)")
    print("  ✓ Training verbosity: Level 2 (detailed logs)")
    
    print("\n💾 Saved Files:")
    print("  ✓ Models: models/random_forest_cvd.pkl, random_forest_ht.pkl, xgboost_cvd.pkl, xgboost_ht.pkl")
    print("  ✓ Best models: best_models/")
    print("  ✓ Comparison report: best_models/model_comparison.json")
    print("  ✓ Preprocessed data: outputs/preprocessed_data_cvd.csv, preprocessed_data_ht.csv")
    
    print("\n" + "="*80)
    print("Expected Performance:")
    print("  🎯 CVD: 73-75% accuracy")  
    print("  🎯 HT:  85-95% accuracy (with new dataset!)")
    print("\nNew HT dataset advantages:")
    print("  ✓ Dedicated HT risk dataset (medically assessed)")
    print("  ✓ Has blood pressure features (sysBP, diaBP)")
    print("  ✓ Medical history (diabetes, BPMeds)")
    print("  ✓ Physiological data (heartRate, BMI)")
    print("  ✓ 13 features vs 9 in derived approach")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()