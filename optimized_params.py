"""
Optimized Hyperparameters for CVD & HT Prediction

Parameters tuned based on:
- Dataset size: 70,000 samples
- Feature count: 9-11 features
- Class distribution: CVD (50/50), HT (65/35)
- Binary classification task
"""

# Random Forest - CVD Prediction (Optimized for 85-95% Accuracy)
RANDOM_FOREST_CVD = {
    'n_estimators': 500,          # Many trees for high accuracy
    'max_depth': 18,              # Deep enough for patterns
    'min_samples_split': 15,      # Balanced
    'min_samples_leaf': 5,        # Allow finer splits
    'max_features': 0.75,         # Use most features
    'class_weight': 'balanced',
    'criterion': 'gini',
    'max_samples': 0.85,          # More data per tree
    'bootstrap': True,
    'random_state': 42,
    'n_jobs': None,
    'verbose': 0
}

# Random Forest - HT Prediction (Optimized for Imbalanced Data + High Accuracy)
RANDOM_FOREST_HT = {
    'n_estimators': 600,          # Even more trees for harder task
    'max_depth': 15,              # Deep enough with regularization
    'min_samples_split': 20,      # Prevent overfitting
    'min_samples_leaf': 8,        # Not too strict
    'max_features': 0.85,         # Use most features (we have good BP features now)
    'class_weight': 'balanced',   # Critical for imbalance
    'criterion': 'gini',
    'max_samples': 0.75,          # Diversity
    'bootstrap': True,
    'random_state': 42,
    'n_jobs': None,
    'verbose': 0
}

# XGBoost - CVD Prediction (Optimized for High Accuracy)
XGBOOST_CVD = {
    'n_estimators': 500,          # Many trees with slow learning
    'max_depth': 7,               # Deeper for patterns
    'learning_rate': 0.04,        # Slower = better accuracy
    'subsample': 0.85,            # Use more samples
    'colsample_bytree': 0.85,     # Use more features
    'min_child_weight': 2,        # Allow finer splits
    'gamma': 0.05,                # Less regularization for accuracy
    'reg_alpha': 0.05,            # Light L1
    'reg_lambda': 0.8,            # Moderate L2
    'random_state': 42,
    'eval_metric': 'logloss',
    'tree_method': 'auto',
    'n_jobs': -1,
    'verbosity': 0
}

# XGBoost - HT Prediction (Optimized for Imbalanced Data + High Accuracy)
XGBOOST_HT = {
    'n_estimators': 600,          # Many trees for harder task
    'max_depth': 6,               # Balanced depth
    'learning_rate': 0.025,       # Very slow for precision
    'subsample': 0.75,            # Diversity
    'colsample_bytree': 0.8,      # Use most features
    'min_child_weight': 4,        # Protect minority class
    'gamma': 0.15,                # Moderate regularization
    'reg_alpha': 0.2,             # L1 for feature selection
    'reg_lambda': 1.5,            # L2 for stability
    'scale_pos_weight': 1.83,     # Will be updated dynamically
    'random_state': 42,
    'eval_metric': 'logloss',
    'tree_method': 'auto',
    'n_jobs': -1,
    'verbosity': 0
}


def get_optimized_params(model_type: str, prediction_task: str):
    """
    Get optimized hyperparameters for specific model and task
    
    Args:
        model_type: 'random_forest' or 'xgboost'
        prediction_task: 'cvd' or 'ht'
    
    Returns:
        dict: Optimized hyperparameters
    """
    params_map = {
        ('random_forest', 'cvd'): RANDOM_FOREST_CVD,
        ('random_forest', 'ht'): RANDOM_FOREST_HT,
        ('xgboost', 'cvd'): XGBOOST_CVD,
        ('xgboost', 'ht'): XGBOOST_HT,
    }
    
    key = (model_type.lower(), prediction_task.lower())
    if key not in params_map:
        raise ValueError(f"Invalid combination: {model_type}, {prediction_task}")
    
    return params_map[key].copy()


def print_parameter_summary():
    """Print summary of all optimized parameters"""
    print("\n" + "="*80)
    print("OPTIMIZED HYPERPARAMETERS SUMMARY")
    print("="*80)
    
    print("\n🌲 RANDOM FOREST - CVD")
    print("-"*80)
    for k, v in RANDOM_FOREST_CVD.items():
        print(f"  {k:<20}: {v}")
    
    print("\n🌲 RANDOM FOREST - HT (Imbalanced Data Optimized)")
    print("-"*80)
    for k, v in RANDOM_FOREST_HT.items():
        print(f"  {k:<20}: {v}")
    
    print("\n⚡ XGBOOST - CVD")
    print("-"*80)
    for k, v in XGBOOST_CVD.items():
        print(f"  {k:<20}: {v}")
    
    print("\n⚡ XGBOOST - HT (Imbalanced Data Optimized)")
    print("-"*80)
    for k, v in XGBOOST_HT.items():
        print(f"  {k:<20}: {v}")
    
    print("\n" + "="*80)
    print("KEY OPTIMIZATIONS FOR IMBALANCED HT DATA:")
    print("="*80)
    print("  • More trees (400 vs 300)")
    print("  • Shallower depth (5-12 vs 15-20)")
    print("  • Higher min_samples for minority class protection")
    print("  • Slower learning rate (0.03 vs 0.05-0.1)")
    print("  • Stronger regularization (L1+L2)")
    print("  • scale_pos_weight for XGBoost (1.83)")
    print("  • class_weight='balanced' for Random Forest")
    print("="*80 + "\n")


if __name__ == "__main__":
    print_parameter_summary()