"""
XGBoost Trainer Module

Trains XGBoost classifiers for CVD and HT prediction with device optimization.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import joblib
import os
import sys
from typing import Tuple, Dict, Any
import warnings

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.device_config import DeviceConfig


class XGBoostTrainer:
    """
    Trains and evaluates XGBoost classifiers with device optimization
    """
    
    # Default hyperparameters (will be updated with device config)
    DEFAULT_PARAMS = {
        'n_estimators': 200,
        'max_depth': 8,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'eval_metric': 'logloss',
        'tree_method': 'auto',  # Will be set by device config
        'n_jobs': -1,
        'verbosity': 2  # Changed from 0 to 2 to show training progress
    }
    
    def __init__(self, params: Dict[str, Any] = None, use_device_optimization: bool = True):
        """
        Initialize XGBoost trainer
        
        Args:
            params: Custom hyperparameters (will merge with defaults)
            use_device_optimization: Whether to use device-optimized settings
        """
        self.params = self.DEFAULT_PARAMS.copy()
        
        # Apply device optimization
        if use_device_optimization:
            device_info = DeviceConfig.get_device()
            device_params = DeviceConfig.configure_xgboost(device_info)
            self.params.update(device_params)
            self.device_info = device_info
        else:
            self.device_info = None
        
        # Override with custom params
        if params:
            self.params.update(params)
        
        self.model = None
        self.feature_names = None
        self.train_score = None
        self.test_score = None
        self.cv_scores = None
    
    def train(self,
             X_train: pd.DataFrame,
             y_train: pd.Series,
             X_test: pd.DataFrame = None,
             y_test: pd.Series = None,
             cv_folds: int = 0,  # Changed from 5 to 0 to disable by default
             verbose: bool = True) -> 'XGBoostTrainer':
        """
        Train XGBoost model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features (optional)
            y_test: Test labels (optional)
            cv_folds: Number of cross-validation folds
            verbose: Whether to print training info
        
        Returns:
            self: Trained model
        """
        if verbose:
            print("\n" + "="*70)
            print("TRAINING XGBOOST CLASSIFIER")
            print("="*70)
            
            if self.device_info:
                print(f"\nDevice: {self.device_info['name']} ({self.device_info['type'].upper()})")
            
            print(f"\nTraining set: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
            if X_test is not None:
                print(f"Test set: {X_test.shape[0]:,} samples")
            
            print(f"\nHyperparameters:")
            for key, value in self.params.items():
                print(f"  - {key}: {value}")
        
        # Store feature names
        self.feature_names = X_train.columns.tolist()
        
        # Initialize and train model
        if verbose:
            print(f"\nTraining model...")
        
        self.model = xgb.XGBClassifier(**self.params)
        self.model.fit(X_train, y_train)
        
        # Training score
        train_pred = self.model.predict(X_train)
        self.train_score = {
            'accuracy': accuracy_score(y_train, train_pred),
            'f1_score': f1_score(y_train, train_pred),
            'roc_auc': roc_auc_score(y_train, self.model.predict_proba(X_train)[:, 1])
        }
        
        if verbose:
            print(f"\nTraining Scores:")
            print(f"  - Accuracy: {self.train_score['accuracy']:.4f}")
            print(f"  - F1-Score: {self.train_score['f1_score']:.4f}")
            print(f"  - ROC-AUC: {self.train_score['roc_auc']:.4f}")
        
        # Test score
        if X_test is not None and y_test is not None:
            test_pred = self.model.predict(X_test)
            self.test_score = {
                'accuracy': accuracy_score(y_test, test_pred),
                'f1_score': f1_score(y_test, test_pred),
                'roc_auc': roc_auc_score(y_test, self.model.predict_proba(X_test)[:, 1])
            }
            
            if verbose:
                print(f"\nTest Scores:")
                print(f"  - Accuracy: {self.test_score['accuracy']:.4f}")
                print(f"  - F1-Score: {self.test_score['f1_score']:.4f}")
                print(f"  - ROC-AUC: {self.test_score['roc_auc']:.4f}")
        
        # Cross-validation
        if cv_folds > 0:
            if verbose:
                print(f"\nPerforming {cv_folds}-fold cross-validation...")
            
            cv_scores_acc = cross_val_score(self.model, X_train, y_train, 
                                           cv=cv_folds, scoring='accuracy', n_jobs=-1)
            cv_scores_f1 = cross_val_score(self.model, X_train, y_train, 
                                          cv=cv_folds, scoring='f1', n_jobs=-1)
            cv_scores_roc = cross_val_score(self.model, X_train, y_train, 
                                           cv=cv_folds, scoring='roc_auc', n_jobs=-1)
            
            self.cv_scores = {
                'accuracy': {'mean': cv_scores_acc.mean(), 'std': cv_scores_acc.std()},
                'f1_score': {'mean': cv_scores_f1.mean(), 'std': cv_scores_f1.std()},
                'roc_auc': {'mean': cv_scores_roc.mean(), 'std': cv_scores_roc.std()}
            }
            
            if verbose:
                print(f"\nCross-Validation Scores ({cv_folds}-fold):")
                print(f"  - Accuracy: {self.cv_scores['accuracy']['mean']:.4f} "
                      f"(±{self.cv_scores['accuracy']['std']:.4f})")
                print(f"  - F1-Score: {self.cv_scores['f1_score']['mean']:.4f} "
                      f"(±{self.cv_scores['f1_score']['std']:.4f})")
                print(f"  - ROC-AUC: {self.cv_scores['roc_auc']['mean']:.4f} "
                      f"(±{self.cv_scores['roc_auc']['std']:.4f})")
        
        if verbose:
            print("\n" + "="*70 + "\n")
        
        return self
    
    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance scores
        
        Returns:
            pd.Series: Feature importance scores
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
        
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names
        ).sort_values(ascending=False)
    
    def save(self, filepath: str) -> None:
        """
        Save trained model
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"Model saved to: {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'XGBoostTrainer':
        """
        Load a saved model
        
        Args:
            filepath: Path to the saved model
        
        Returns:
            XGBoostTrainer: Loaded model
        """
        return joblib.load(filepath)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Features
        
        Returns:
            np.ndarray: Predictions
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probabilities
        
        Args:
            X: Features
        
        Returns:
            np.ndarray: Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
        return self.model.predict_proba(X)


def train_cvd_model(X_train, y_train, X_test, y_test, save_path='models/xgboost_cvd.pkl'):
    """
    Train XGBoost model for CVD prediction
    """
    print("\n" + "="*80)
    print("TRAINING XGBOOST - CVD PREDICTION")
    print("="*80)
    
    trainer = XGBoostTrainer(use_device_optimization=True)
    trainer.train(X_train, y_train, X_test, y_test, verbose=True)
    trainer.save(save_path)
    
    # Print feature importance
    print("\nTop 10 Important Features for CVD:")
    importance = trainer.get_feature_importance()
    for i, (feat, imp) in enumerate(importance.head(10).items(), 1):
        print(f"  {i:2d}. {feat:<15} ({imp:.4f})")
    
    return trainer


def train_ht_model(X_train, y_train, X_test, y_test, save_path='models/xgboost_ht.pkl'):
    """
    Train XGBoost model for HT prediction with class imbalance handling
    """
    print("\n" + "="*80)
    print("TRAINING XGBOOST - HYPERTENSION PREDICTION")
    print("="*80)
    
    # Calculate scale_pos_weight for imbalanced data
    neg_samples = (y_train == 0).sum()
    pos_samples = (y_train == 1).sum()
    scale_pos_weight = neg_samples / pos_samples
    
    print(f"\nClass Distribution:")
    print(f"  - Negative samples (0): {neg_samples:,}")
    print(f"  - Positive samples (1): {pos_samples:,}")
    print(f"  - Scale pos weight: {scale_pos_weight:.2f}")
    
    # Use scale_pos_weight for imbalanced data
    ht_params = {'scale_pos_weight': scale_pos_weight}
    trainer = XGBoostTrainer(params=ht_params, use_device_optimization=True)
    trainer.train(X_train, y_train, X_test, y_test, verbose=True)
    trainer.save(save_path)
    
    # Print feature importance
    print("\nTop 10 Important Features for HT:")
    importance = trainer.get_feature_importance()
    for i, (feat, imp) in enumerate(importance.head(10).items(), 1):
        print(f"  {i:2d}. {feat:<15} ({imp:.4f})")
    
    return trainer


def main():
    """
    Test XGBoost trainer
    """
    from preprocessing.preprocessing_pipeline import PreprocessingPipeline
    
    # Run preprocessing
    print("Running preprocessing pipeline...")
    pipeline = PreprocessingPipeline(random_state=42)
    df, X_cvd, X_ht = pipeline.run_full_pipeline(
        data_path='data/CVD&HT_DataSet.csv',
        save_preprocessed=False,
        verbose=False
    )
    
    # Prepare targets
    y_cvd = df['cardio']
    y_ht = df['ht']
    
    # Split data for CVD
    X_train_cvd, X_test_cvd, y_train_cvd, y_test_cvd = train_test_split(
        X_cvd, y_cvd, test_size=0.2, random_state=42, stratify=y_cvd
    )
    
    # Split data for HT
    X_train_ht, X_test_ht, y_train_ht, y_test_ht = train_test_split(
        X_ht, y_ht, test_size=0.2, random_state=42, stratify=y_ht
    )
    
    # Train CVD model
    xgb_cvd = train_cvd_model(X_train_cvd, y_train_cvd, X_test_cvd, y_test_cvd)
    
    # Train HT model
    xgb_ht = train_ht_model(X_train_ht, y_train_ht, X_test_ht, y_test_ht)
    
    print("\n✓ XGBoost training completed successfully!")


if __name__ == "__main__":
    main()