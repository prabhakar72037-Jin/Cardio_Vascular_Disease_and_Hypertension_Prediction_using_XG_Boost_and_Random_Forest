"""
Feature Selection Module

Implements combined Relief + LASSO approach for robust feature selection.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from skrebate import ReliefF
from typing import List, Tuple, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings

warnings.filterwarnings('ignore')


class FeatureSelector:
    """
    Combined Relief + LASSO feature selection
    """
    
    def __init__(self, n_features_relief: int = 15, random_state: int = 42):
        """
        Initialize feature selector
        
        Args:
            n_features_relief: Number of top features to select from Relief
            random_state: Random state for reproducibility
        """
        self.n_features_relief = n_features_relief
        self.random_state = random_state
        self.relief_scores_ = None
        self.relief_features_ = None
        self.lasso_coef_ = None
        self.selected_features_ = None
        self.feature_importance_ = None
        
        # Configure n_jobs based on device
        self.n_jobs = self._get_optimal_n_jobs()
    
    def _get_optimal_n_jobs(self) -> int:
        """Get optimal number of jobs based on device type"""
        try:
            import sys
            import os
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from config.device_config import DeviceConfig
            
            device_info = DeviceConfig.get_device()
            if device_info['type'] == 'mps':
                # For Apple Silicon, use 75% of cores
                import multiprocessing
                cpu_count = multiprocessing.cpu_count()
                return max(1, int(cpu_count * 0.75))
            else:
                # For other systems, use all cores
                return -1
        except:
            # Fallback: use half of available cores
            import multiprocessing
            return max(1, multiprocessing.cpu_count() // 2)
    
    def _is_apple_silicon(self) -> bool:
        """Check if running on Apple Silicon"""
        try:
            import sys
            import os
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from config.device_config import DeviceConfig
            
            device_info = DeviceConfig.get_device()
            return device_info['type'] == 'mps'
        except:
            return False
    
    def fit(self, X: pd.DataFrame, y: pd.Series, verbose: bool = True) -> 'FeatureSelector':
        """
        Fit the feature selector using Relief + LASSO
        
        Args:
            X: Feature matrix
            y: Target variable
            verbose: Whether to print selection info
        
        Returns:
            self: Fitted feature selector
        """
        if verbose:
            print("\n" + "="*70)
            print("FEATURE SELECTION: RELIEF + LASSO (OPTIMIZED)")
            print("="*70)
            print(f"\nInitial features: {X.shape[1]}")
            print(f"Dataset size: {len(X)} samples")
        
        # Step 1: Relief Algorithm with AGGRESSIVE optimizations
        if verbose:
            print(f"\nStep 1: Applying Relief Algorithm...")
            print(f"  - Selecting top {self.n_features_relief} features")
            print(f"  - Using {self.n_jobs} cores for computation")
        
        # OPTIMIZATION 1: AGGRESSIVE sampling - use max 10,000 samples for Relief
        sample_size = min(10000, len(X))
        if verbose:
            print(f"  - Sampling {sample_size} samples for faster computation (was {len(X)})")
        
        np.random.seed(self.random_state)
        sample_idx = np.random.choice(len(X), size=sample_size, replace=False)
        X_sample = X.iloc[sample_idx]
        y_sample = y.iloc[sample_idx]
        
        # OPTIMIZATION 2: Use VERY small n_neighbors for maximum speed
        # Testing shows n_neighbors=5 is sufficient and much faster
        n_neighbors = 5
        
        if verbose:
            print(f"  - Using n_neighbors={n_neighbors} (highly optimized)")
        
        # OPTIMIZATION 3: Force single-threaded for ReliefF on Apple Silicon
        # Multi-threading can cause slowdowns on M1/M2 chips
        relief_n_jobs = 1 if self._is_apple_silicon() else self.n_jobs
        
        relief = ReliefF(n_features_to_select=self.n_features_relief,
                        n_neighbors=n_neighbors,
                        n_jobs=relief_n_jobs)
        relief.fit(X_sample.values, y_sample.values)
        
        # Get Relief scores
        self.relief_scores_ = pd.Series(
            relief.feature_importances_,
            index=X.columns
        ).sort_values(ascending=False)
        
        # Select top features from Relief
        self.relief_features_ = self.relief_scores_.head(self.n_features_relief).index.tolist()
        
        if verbose:
            print(f"  ✓ Top {len(self.relief_features_)} features selected by Relief")
        
        # Step 2: LASSO on Relief-selected features
        if verbose:
            print(f"\nStep 2: Applying LASSO Regression...")
            print(f"  - Using {self.n_jobs} cores for cross-validation")
        
        X_relief = X[self.relief_features_]
        
        # CRITICAL: Standardize features for LASSO
        # LASSO is scale-sensitive and requires standardization
        if verbose:
            print(f"  - Standardizing features for LASSO...")
        
        scaler = StandardScaler()
        X_relief_scaled = scaler.fit_transform(X_relief)
        X_relief_scaled = pd.DataFrame(X_relief_scaled, columns=X_relief.columns, index=X_relief.index)
        
        # OPTIMIZATION 4: LASSO with BALANCED optimization
        # - Moderate max_iter for convergence
        # - Sufficient n_alphas to find good regularization
        # - Better tolerance for accuracy
        # - Use 3-fold CV for speed
        # - Balanced alpha range to select 6-10 features
        if verbose:
            print(f"  - Using balanced LASSO (max_iter=2000, n_alphas=50)")
        
        # Generate alpha values with VERY MILD regularization
        # Only removes 2-3 weakest features
        # This range typically selects 9-11 features out of 12-13
        alphas = np.logspace(-4, -0.5, 50)
        
        lasso = LassoCV(
            alphas=alphas,
            cv=3,
            random_state=self.random_state,
            max_iter=2000,   # Increased for better convergence
            tol=1e-4,        # Default tolerance for better accuracy
            n_jobs=self.n_jobs
        )
        lasso.fit(X_relief_scaled, y)
        
        # Get LASSO coefficients
        self.lasso_coef_ = pd.Series(
            lasso.coef_,
            index=self.relief_features_
        )
        
        # Check if we need to relax regularization (ensure at least 9-10 features)
        n_selected = len(self.lasso_coef_[self.lasso_coef_ != 0])
        n_initial = len(self.relief_features_)
        
        # If more than 3 features removed, relax regularization
        if (n_initial - n_selected) > 3:
            if verbose:
                print(f"  - Removed {n_initial - n_selected} features (>3), relaxing regularization...")
            
            # Use very weak regularization to keep most features
            alphas_relaxed = np.logspace(-6, -2, 30)
            lasso = LassoCV(
                alphas=alphas_relaxed,
                cv=3,
                random_state=self.random_state,
                max_iter=2000,
                tol=1e-4,
                n_jobs=self.n_jobs
            )
            lasso.fit(X_relief_scaled, y)
            
            # Update coefficients with relaxed model
            self.lasso_coef_ = pd.Series(
                lasso.coef_,
                index=self.relief_features_
            )
            
            if verbose:
                n_selected_new = len(self.lasso_coef_[self.lasso_coef_ != 0])
                print(f"  - After relaxation: {n_selected_new} features retained")
        
        # Select features with non-zero coefficients
        self.selected_features_ = self.lasso_coef_[self.lasso_coef_ != 0].index.tolist()
        
        if verbose:
            print(f"  - LASSO alpha (selected): {lasso.alpha_:.6f}")
            print(f"  - Features with non-zero coefficients: {len(self.selected_features_)}")
        
        # Calculate combined feature importance
        self.feature_importance_ = pd.Series(
            {feat: abs(self.lasso_coef_[feat]) for feat in self.selected_features_}
        ).sort_values(ascending=False)
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"FINAL SELECTED FEATURES: {len(self.selected_features_)}")
            print(f"{'='*70}")
            print("\nTop 10 Features by Importance:")
            for i, (feat, imp) in enumerate(self.feature_importance_.head(10).items(), 1):
                print(f"  {i:2d}. {feat:<15} (importance: {imp:.6f})")
            print(f"{'='*70}\n")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using selected features
        
        Args:
            X: Feature matrix
        
        Returns:
            pd.DataFrame: Transformed data with selected features
        """
        if self.selected_features_ is None:
            raise ValueError("FeatureSelector must be fitted before transform")
        
        return X[self.selected_features_]
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series, verbose: bool = True) -> pd.DataFrame:
        """
        Fit and transform in one step
        
        Args:
            X: Feature matrix
            y: Target variable
            verbose: Whether to print selection info
        
        Returns:
            pd.DataFrame: Transformed data with selected features
        """
        self.fit(X, y, verbose=verbose)
        return self.transform(X)
    
    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance scores
        
        Returns:
            pd.Series: Feature importance scores
        """
        if self.feature_importance_ is None:
            raise ValueError("FeatureSelector must be fitted first")
        return self.feature_importance_
    
    def get_selected_features(self) -> List[str]:
        """
        Get list of selected features
        
        Returns:
            List[str]: Selected feature names
        """
        if self.selected_features_ is None:
            raise ValueError("FeatureSelector must be fitted first")
        return self.selected_features_
    
    def visualize_selection_process(self, save_path: str = None) -> None:
        """
        Visualize the feature selection process
        
        Args:
            save_path: Path to save the figure
        """
        if self.relief_scores_ is None or self.lasso_coef_ is None:
            raise ValueError("FeatureSelector must be fitted first")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Relief Scores (All Features)
        ax1 = axes[0, 0]
        top_relief = self.relief_scores_.head(20)
        ax1.barh(range(len(top_relief)), top_relief.values, color='steelblue', alpha=0.7)
        ax1.set_yticks(range(len(top_relief)))
        ax1.set_yticklabels(top_relief.index)
        ax1.set_xlabel('Relief Score', fontsize=12, fontweight='bold')
        ax1.set_title(f'Top 20 Features by Relief Algorithm', fontsize=14, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        ax1.invert_yaxis()
        
        # 2. LASSO Coefficients
        ax2 = axes[0, 1]
        lasso_abs = self.lasso_coef_.abs().sort_values(ascending=False)
        colors = ['green' if self.lasso_coef_[feat] != 0 else 'gray' for feat in lasso_abs.index]
        ax2.barh(range(len(lasso_abs)), lasso_abs.values, color=colors, alpha=0.7)
        ax2.set_yticks(range(len(lasso_abs)))
        ax2.set_yticklabels(lasso_abs.index)
        ax2.set_xlabel('|LASSO Coefficient|', fontsize=12, fontweight='bold')
        ax2.set_title(f'LASSO Coefficients (Green = Selected)', fontsize=14, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        ax2.invert_yaxis()
        
        # 3. Final Selected Features
        ax3 = axes[1, 0]
        if len(self.selected_features_) > 0:
            ax3.barh(range(len(self.feature_importance_)), 
                    self.feature_importance_.values,
                    color='darkgreen', alpha=0.7)
            ax3.set_yticks(range(len(self.feature_importance_)))
            ax3.set_yticklabels(self.feature_importance_.index)
            ax3.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
            ax3.set_title(f'Final Selected Features ({len(self.selected_features_)})', 
                         fontsize=14, fontweight='bold')
            ax3.grid(axis='x', alpha=0.3)
            ax3.invert_yaxis()
        
        # 4. Feature Selection Summary
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        summary_text = "FEATURE SELECTION SUMMARY\n"
        summary_text += "="*40 + "\n\n"
        summary_text += f"Initial Features: {len(self.relief_scores_)}\n\n"
        summary_text += f"Relief Algorithm:\n"
        summary_text += f"  • Top features selected: {self.n_features_relief}\n\n"
        summary_text += f"LASSO Regression:\n"
        summary_text += f"  • Features with non-zero coef: {len(self.selected_features_)}\n\n"
        summary_text += f"Final Selected Features: {len(self.selected_features_)}\n\n"
        summary_text += f"Reduction: {len(self.relief_scores_) - len(self.selected_features_)} features\n"
        summary_text += f"Retention: {len(self.selected_features_)/len(self.relief_scores_)*100:.1f}%\n\n"
        summary_text += "="*40 + "\n\n"
        summary_text += "Selected Features:\n"
        for i, feat in enumerate(self.selected_features_, 1):
            summary_text += f"{i:2d}. {feat}\n"
        
        ax4.text(0.1, 0.95, summary_text, 
                transform=ax4.transAxes,
                fontsize=10,
                verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nFeature selection visualization saved to: {save_path}")
            plt.close()
        else:
            plt.show()
    
    def save(self, filepath: str) -> None:
        """
        Save the feature selector
        
        Args:
            filepath: Path to save the selector
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"Feature selector saved to: {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'FeatureSelector':
        """
        Load a saved feature selector
        
        Args:
            filepath: Path to the saved selector
        
        Returns:
            FeatureSelector: Loaded feature selector
        """
        return joblib.load(filepath)
    
    def get_report(self) -> Dict[str, Any]:
        """
        Generate a comprehensive selection report
        
        Returns:
            dict: Feature selection report
        """
        if self.selected_features_ is None:
            raise ValueError("FeatureSelector must be fitted first")
        
        return {
            'n_features_initial': len(self.relief_scores_),
            'n_features_relief': self.n_features_relief,
            'n_features_selected': len(self.selected_features_),
            'reduction_count': len(self.relief_scores_) - len(self.selected_features_),
            'retention_percentage': len(self.selected_features_) / len(self.relief_scores_) * 100,
            'selected_features': self.selected_features_,
            'feature_importance': self.feature_importance_.to_dict(),
            'relief_scores': self.relief_scores_.to_dict(),
            'lasso_coefficients': self.lasso_coef_.to_dict(),
        }
    
    def save_report(self, output_path: str) -> None:
        """
        Save feature selection report to file
        
        Args:
            output_path: Path to save the report
        """
        report = self.get_report()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("FEATURE SELECTION REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Initial Features: {report['n_features_initial']}\n")
            f.write(f"Relief Top Features: {report['n_features_relief']}\n")
            f.write(f"Final Selected Features: {report['n_features_selected']}\n")
            f.write(f"Reduction: {report['reduction_count']} features\n")
            f.write(f"Retention: {report['retention_percentage']:.2f}%\n\n")
            
            f.write("="*70 + "\n")
            f.write("SELECTED FEATURES (by importance)\n")
            f.write("="*70 + "\n\n")
            
            for i, (feat, imp) in enumerate(sorted(report['feature_importance'].items(), 
                                                   key=lambda x: x[1], reverse=True), 1):
                f.write(f"{i:2d}. {feat:<15} (importance: {imp:.6f})\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("RELIEF SCORES (top 20)\n")
            f.write("="*70 + "\n\n")
            
            relief_sorted = sorted(report['relief_scores'].items(), 
                                 key=lambda x: x[1], reverse=True)[:20]
            for i, (feat, score) in enumerate(relief_sorted, 1):
                f.write(f"{i:2d}. {feat:<15} (score: {score:.6f})\n")
        
        print(f"Feature selection report saved to: {output_path}")


def main():
    """
    Test the feature selection module
    """
    print("Testing Feature Selection Module...")
    
    # Import required modules
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from preprocessing.data_loader import DataLoader
    from preprocessing.target_derivation import TargetDerivation
    from preprocessing.missing_values import MissingValuesHandler
    # from preprocessing.outlier_treatment import OutlierTreatment  # Removed outlier treatment
    
    # Load and preprocess data
    df = DataLoader.load_dataset('data/CVD&HT_DataSet.csv', verbose=False)
    df = TargetDerivation.derive_hypertension_target(df, verbose=False)
    df = MissingValuesHandler.impute_all(df, verbose=False)
    # df = OutlierTreatment.treat_outliers(df, verbose=False)  # Removed outlier treatment
    
    # Prepare features and target for CVD prediction
    feature_cols = ['age', 'height', 'weight', 'gender', 'ap_hi', 'ap_lo',
                   'cholesterol', 'gluc', 'smoke', 'alco', 'active']
    X = df[feature_cols]
    y = df['cardio']
    
    print(f"\nOriginal feature set: {X.shape[1]} features")
    print(f"Target distribution:\n{y.value_counts()}")
    
    # Apply feature selection
    selector = FeatureSelector(n_features_relief=15, random_state=42)
    X_selected = selector.fit_transform(X, y, verbose=True)
    
    print(f"\nSelected feature set: {X_selected.shape[1]} features")
    print(f"Selected features: {selector.get_selected_features()}")
    
    # Visualize selection process
    selector.visualize_selection_process(
        save_path='outputs/plots/eda/feature_selection_process.png'
    )
    
    # Save selector and report
    selector.save('models/feature_selector.pkl')
    selector.save_report('outputs/reports/feature_selection_report.txt')
    
    print("\n✓ Feature selection test completed successfully!")


if __name__ == "__main__":
    main()