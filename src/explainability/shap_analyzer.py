"""
SHAP Analyzer Module

Generates SHAP explanations for model predictions including Force and Summary plots.
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import joblib
import os
import sys
from typing import Any, Dict, Tuple
import warnings

warnings.filterwarnings('ignore')

# Add project root to path to allow 'src' imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

# Also add parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SHAPAnalyzer:
    """
    Handles SHAP analysis for model explainability
    """
    
    def __init__(self, model: Any, model_name: str):
        """
        Initialize SHAP analyzer
        
        Args:
            model: Trained model (RandomForest or XGBoost)
            model_name: Name of the model
        """
        self.model = model
        self.model_name = model_name
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
    
    def initialize_explainer(self, X_background: pd.DataFrame, verbose: bool = True) -> None:
        """
        Initialize SHAP TreeExplainer with background data
        
        Args:
            X_background: Background data for SHAP (usually a sample from training data)
            verbose: Whether to print initialization info
        """
        if verbose:
            print(f"\nInitializing SHAP explainer for {self.model_name}...")
            print(f"Background data shape: {X_background.shape}")
        
        # Use TreeExplainer for tree-based models
        # Use "interventional" for small background datasets (more robust)
        self.explainer = shap.TreeExplainer(self.model, X_background,
                                            feature_perturbation="interventional")
        
        if verbose:
            print("✓ SHAP explainer initialized successfully")
    
    def compute_shap_values(self, X: pd.DataFrame, verbose: bool = True) -> np.ndarray:
        """
        Compute SHAP values for given data
        
        Args:
            X: Data to explain
            verbose: Whether to print computation info
        
        Returns:
            np.ndarray: SHAP values
        """
        if self.explainer is None:
            raise ValueError("Explainer must be initialized first")
        
        if verbose:
            print(f"\nComputing SHAP values for {X.shape[0]} samples...")
        
        # Compute SHAP values with additivity check disabled
        # (Strict numerical precision not needed for visualization)
        shap_values = self.explainer.shap_values(X, check_additivity=False)
        
        # For binary classification, shap_values might be a list
        if isinstance(shap_values, list):
            # Use SHAP values for positive class
            self.shap_values = shap_values[1]
        else:
            self.shap_values = shap_values
        
        self.expected_value = self.explainer.expected_value
        if isinstance(self.expected_value, list):
            self.expected_value = self.expected_value[1]
        
        if verbose:
            print(f"✓ SHAP values computed: shape {self.shap_values.shape}")
        
        return self.shap_values
    
    def plot_summary(self, X: pd.DataFrame, save_path: str = None, max_display: int = 20) -> None:
        """
        Create SHAP summary plot showing global feature importance
        
        Args:
            X: Feature data
            save_path: Path to save the plot
            max_display: Maximum number of features to display
        """
        if self.shap_values is None:
            raise ValueError("SHAP values must be computed first")
        
        plt.figure(figsize=(12, 8))
        shap.summary_plot(self.shap_values, X, max_display=max_display, show=False)
        plt.title(f'SHAP Summary Plot - {self.model_name}', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Summary plot saved to: {save_path}")
            plt.close()
        else:
            plt.show()
    
    def plot_force(self, 
                  X: pd.DataFrame, 
                  index: int = 0,
                  matplotlib: bool = True,
                  save_path: str = None) -> Any:
        """
        Create SHAP force plot for individual prediction
        
        Args:
            X: Feature data
            index: Index of the sample to explain
            matplotlib: Whether to use matplotlib (True) or HTML (False)
            save_path: Path to save the plot (only for matplotlib)
        
        Returns:
            Force plot object
        """
        if self.shap_values is None:
            raise ValueError("SHAP values must be computed first")
        
        if matplotlib:
            # Use matplotlib version - Updated for SHAP v0.20+
            try:
                plt.figure(figsize=(20, 3))
                shap.plots.force(
                    self.expected_value,
                    self.shap_values[index],
                    X.iloc[index],
                    matplotlib=True,
                    show=False
                )
                plt.title(f'SHAP Force Plot - {self.model_name} (Sample {index})',
                         fontsize=14, fontweight='bold')
                plt.tight_layout()
                
                if save_path:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    plt.savefig(save_path, dpi=300, bbox_inches='tight')
                    print(f"✓ Force plot saved to: {save_path}")
                    plt.close()
                else:
                    plt.show()
                
                return None
            except Exception as e:
                # Fallback: Just skip force plot if it fails
                print(f"  ⚠️  Force plot skipped (SHAP API issue): {str(e)}")
                if save_path:
                    # Create a placeholder message
                    plt.figure(figsize=(10, 2))
                    plt.text(0.5, 0.5, 'Force plot not available\n(SHAP v0.20+ compatibility issue)',
                            ha='center', va='center', fontsize=14)
                    plt.axis('off')
                    plt.savefig(save_path, dpi=150, bbox_inches='tight')
                    plt.close()
                return None
        else:
            # Return HTML version for web display
            try:
                return shap.plots.force(
                    self.expected_value,
                    self.shap_values[index],
                    X.iloc[index]
                )
            except:
                return shap.force_plot(
                    self.expected_value,
                    self.shap_values[index],
                    X.iloc[index]
                )
    
    def plot_waterfall(self, X: pd.DataFrame, index: int = 0, save_path: str = None) -> None:
        """
        Create SHAP waterfall plot for individual prediction
        
        Args:
            X: Feature data
            index: Index of the sample to explain
            save_path: Path to save the plot
        """
        if self.shap_values is None:
            raise ValueError("SHAP values must be computed first")
        
        # Create explanation object
        explanation = shap.Explanation(
            values=self.shap_values[index],
            base_values=self.expected_value,
            data=X.iloc[index].values,
            feature_names=X.columns.tolist()
        )
        
        plt.figure(figsize=(10, 8))
        shap.waterfall_plot(explanation, show=False)
        plt.title(f'SHAP Waterfall Plot - {self.model_name}', 
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Waterfall plot saved to: {save_path}")
            plt.close()
        else:
            plt.show()
    
    def get_feature_importance(self) -> pd.Series:
        """
        Get mean absolute SHAP values as feature importance
        
        Returns:
            pd.Series: Feature importance scores
        """
        if self.shap_values is None:
            raise ValueError("SHAP values must be computed first")
        
        importance = np.abs(self.shap_values).mean(axis=0)
        return pd.Series(importance, index=self.explainer.feature_names).sort_values(ascending=False)
    
    def save(self, filepath: str) -> None:
        """
        Save SHAP analyzer
        
        Args:
            filepath: Path to save the analyzer
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"SHAP analyzer saved to: {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'SHAPAnalyzer':
        """
        Load saved SHAP analyzer
        
        Args:
            filepath: Path to the saved analyzer
        
        Returns:
            SHAPAnalyzer: Loaded analyzer
        """
        return joblib.load(filepath)


def analyze_all_models(X_train_dict: Dict[str, pd.DataFrame],
                       X_test_dict: Dict[str, pd.DataFrame],
                       model_paths: Dict[str, str],
                       output_dir: str = 'outputs/plots/shap',
                       background_samples: int = 50,
                       test_samples: int = 500):
    """
    Generate SHAP analyses for all models (OPTIMIZED for speed)
    
    Args:
        X_train_dict: Dictionary of training data {model_key: X_train}
        X_test_dict: Dictionary of test data {model_key: X_test}
        model_paths: Dictionary of model paths {model_key: path}
        output_dir: Directory to save SHAP plots
        background_samples: Number of background samples (reduced to 50 for speed)
        test_samples: Number of test samples to analyze (reduced to 500 for speed)
    """
    print("\n" + "="*80)
    print("GENERATING SHAP ANALYSES FOR ALL MODELS (OPTIMIZED)")
    print("="*80)
    print(f"Background samples: {background_samples} (faster initialization)")
    print(f"Test samples: {test_samples} (faster computation)")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    total_models = len(model_paths)
    for idx, (model_key, model_path) in enumerate(model_paths.items(), 1):
        print(f"\n{'='*80}")
        print(f"[{idx}/{total_models}] Analyzing: {model_key.upper()}")
        print(f"{'='*80}")
        
        # Check if plots already exist (skip if they do)
        summary_path = os.path.join(output_dir, f'{model_key}_summary.png')
        force_path = os.path.join(output_dir, f'{model_key}_force_sample.png')
        
        if os.path.exists(summary_path) and os.path.exists(force_path):
            print(f"  ✓ SHAP plots already exist for {model_key} - skipping")
            print(f"  (Delete plots to regenerate)")
            continue
        
        # Determine which dataset to use
        if 'cvd' in model_key.lower():
            X_train = X_train_dict['cvd']
            X_test = X_test_dict['cvd']
        else:
            X_train = X_train_dict['ht']
            X_test = X_test_dict['ht']
        
        print(f"  Dataset size: Train={len(X_train):,}, Test={len(X_test):,}")
        
        # Load model
        print(f"  Loading model from: {model_path}")
        model_obj = joblib.load(model_path)
        
        # Extract actual model
        if hasattr(model_obj, 'model'):
            model = model_obj.model
        else:
            model = model_obj
        
        # Initialize SHAP analyzer
        analyzer = SHAPAnalyzer(model, model_key)
        
        # Sample background data (OPTIMIZED: only 50 samples)
        if len(X_train) > background_samples:
            X_background = X_train.sample(n=background_samples, random_state=42)
            print(f"  Using {background_samples} background samples (sampled from {len(X_train):,})")
        else:
            X_background = X_train
            print(f"  Using all {len(X_train)} samples as background")
        
        print(f"  Initializing SHAP explainer...")
        analyzer.initialize_explainer(X_background, verbose=False)
        print(f"  ✓ SHAP explainer initialized")
        
        # Sample test data for SHAP (OPTIMIZED: only 500 samples instead of 14K)
        if len(X_test) > test_samples:
            X_test_sample = X_test.sample(n=test_samples, random_state=42)
            print(f"  Computing SHAP on {test_samples} samples (sampled from {len(X_test):,}) for speed...")
        else:
            X_test_sample = X_test
            print(f"  Computing SHAP on all {len(X_test)} test samples...")
        
        # Compute SHAP values
        analyzer.compute_shap_values(X_test_sample, verbose=False)
        print(f"  ✓ SHAP values computed")
        
        # Generate summary plot only (force plots removed per user request)
        print(f"  Generating summary plot...")
        analyzer.plot_summary(X_test_sample, save_path=summary_path)
        
        # Print top features
        print(f"\n  Top 10 Important Features (by mean |SHAP value|):")
        importance = analyzer.get_feature_importance()
        for i, (feat, imp) in enumerate(importance.head(10).items(), 1):
            print(f"    {i:2d}. {feat:<15} ({imp:.4f})")
        
        print(f"\n  ✓ SHAP summary plot saved for {model_key} ({idx}/{total_models})")
        print(f"  ✓ Plot saved to: {summary_path}")
    
    print("\n" + "="*80)
    print("ALL SHAP ANALYSES COMPLETED")
    print("="*80)
    print(f"\nPlots saved to: {output_dir}")
    print("="*80 + "\n")


def main():
    """
    Run SHAP analysis on all trained models (dual-dataset approach)
    """
    from sklearn.model_selection import train_test_split
    
    # Load preprocessed data (dual-dataset approach)
    print("Loading preprocessed data...")
    
    # Check which preprocessed files exist
    if os.path.exists('outputs/preprocessed_data_cvd.csv') and os.path.exists('outputs/preprocessed_data_ht.csv'):
        print("  Using new dual-dataset files")
        df_cvd = pd.read_csv('outputs/preprocessed_data_cvd.csv')
        df_ht = pd.read_csv('outputs/preprocessed_data_ht.csv')
        X_cvd = pd.read_csv('outputs/X_cvd_selected.csv')
        X_ht = pd.read_csv('outputs/X_ht_selected.csv')
        
        y_cvd = df_cvd['cardio']
        y_ht = df_ht['ht']
        
    elif os.path.exists('outputs/preprocessed_data.csv'):
        print("  Using legacy single-file approach")
        df = pd.read_csv('outputs/preprocessed_data.csv')
        X_cvd = pd.read_csv('outputs/X_cvd_selected.csv')
        X_ht = pd.read_csv('outputs/X_ht_selected.csv')
        
        y_cvd = df['cardio']
        y_ht = df['ht']
    else:
        print("Error: No preprocessed data found.")
        print("Please run `python train_all_models.py` first.")
        return
    
    print(f"  ✓ CVD data: {len(y_cvd):,} samples, {X_cvd.shape[1]} features")
    print(f"  ✓ HT data: {len(y_ht):,} samples, {X_ht.shape[1]} features")
    
    # Split data (same as training)
    X_train_cvd, X_test_cvd, _, _ = train_test_split(
        X_cvd, y_cvd, test_size=0.2, random_state=42, stratify=y_cvd
    )
    
    X_train_ht, X_test_ht, _, _ = train_test_split(
        X_ht, y_ht, test_size=0.2, random_state=42, stratify=y_ht
    )
    
    print(f"\n  ✓ CVD split: Train={len(X_train_cvd):,}, Test={len(X_test_cvd):,}")
    print(f"  ✓ HT split: Train={len(X_train_ht):,}, Test={len(X_test_ht):,}")
    
    # Prepare data dictionaries
    X_train_dict = {'cvd': X_train_cvd, 'ht': X_train_ht}
    X_test_dict = {'cvd': X_test_cvd, 'ht': X_test_ht}
    
    # Model paths
    model_paths = {
        'random_forest_cvd': 'models/random_forest_cvd.pkl',
        'random_forest_ht': 'models/random_forest_ht.pkl',
        'xgboost_cvd': 'models/xgboost_cvd.pkl',
        'xgboost_ht': 'models/xgboost_ht.pkl',
    }
    
    # Check if models exist
    missing_models = [k for k, v in model_paths.items() if not os.path.exists(v)]
    if missing_models:
        print(f"Error: Missing models: {missing_models}")
        print("Please run `python train_all_models.py` first.")
        return
    
    print("\n" + "="*80)
    print("STARTING SHAP ANALYSIS (HIGHLY OPTIMIZED FOR SPEED)")
    print("="*80)
    print("Optimizations applied:")
    print("  • TreeExplainer (fast for tree models)")
    print("  • Background samples: 50 (was 100)")
    print("  • Test samples: 500 (was 14,000 for CVD!)")
    print("  • Skip existing plots")
    print("\nExpected time: 2-4 minutes (was 30-60 minutes)")
    print("="*80)
    
    # Run SHAP analysis with aggressive optimizations
    analyze_all_models(X_train_dict, X_test_dict, model_paths,
                      background_samples=50, test_samples=500)
    
    print("\n✓ SHAP analysis pipeline completed successfully!")


if __name__ == "__main__":
    main()