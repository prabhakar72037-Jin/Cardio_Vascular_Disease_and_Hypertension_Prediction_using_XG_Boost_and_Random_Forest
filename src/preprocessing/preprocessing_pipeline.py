"""
Preprocessing Pipeline

Unified pipeline that combines all preprocessing steps.
"""

import pandas as pd
import numpy as np
from typing import Tuple
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.data_loader import DataLoader
from preprocessing.target_derivation import TargetDerivation
from preprocessing.missing_values import MissingValuesHandler
# from preprocessing.outlier_treatment import OutlierTreatment  # Removed outlier treatment
from feature_engineering.feature_selection import FeatureSelector


class PreprocessingPipeline:
    """
    Complete preprocessing pipeline for CVD & HT prediction
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize preprocessing pipeline
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.feature_selector_cvd = None
        self.feature_selector_ht = None
    
    def run_full_pipeline(self, 
                         data_path: str,
                         save_preprocessed: bool = True,
                         verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run complete preprocessing pipeline
        
        Args:
            data_path: Path to raw dataset
            save_preprocessed: Whether to save preprocessed data
            verbose: Whether to print progress
        
        Returns:
            tuple: (df_processed, X_cvd, X_ht) - processed dataframe and feature matrices
        """
        if verbose:
            print("\n" + "="*80)
            print("RUNNING COMPLETE PREPROCESSING PIPELINE")
            print("="*80)
        
        # Step 1: Load Data
        if verbose:
            print("\n[1/6] Loading dataset...")
        df = DataLoader.load_dataset(data_path, verbose=verbose)
        
        # Save data quality report
        report = DataLoader.get_data_quality_report(df)
        DataLoader.save_data_quality_report(report, 'outputs/reports/01_data_quality_report.txt')
        
        # Step 2: Derive HT Target
        if verbose:
            print("\n[2/6] Deriving Hypertension target variable...")
        df = TargetDerivation.derive_hypertension_target(df, verbose=verbose)
        TargetDerivation.visualize_target_derivation(
            df, 
            save_path='outputs/plots/eda/ht_target_derivation.png'
        )
        
        # Step 3: Handle Missing Values
        if verbose:
            print("\n[3/6] Handling missing values...")
        df_before_imputation = df.copy()
        df = MissingValuesHandler.impute_all(df, verbose=verbose)
        MissingValuesHandler.save_imputation_report(
            df_before_imputation,
            df,
            'outputs/reports/02_missing_values_report.txt'
        )
        
        # Step 4: Feature Engineering - Create BMI
        if verbose:
            print("\n[4/7] Creating BMI feature...")
        
        df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
        
        if verbose:
            print(f"  ✓ BMI feature created")
            print(f"  - BMI range: {df['bmi'].min():.1f} - {df['bmi'].max():.1f}")
            print(f"  - BMI mean: {df['bmi'].mean():.1f}")
        
        # Step 5: EDA - Correlation Coefficient Matrix
        if verbose:
            print("\n[5/7] Generating EDA: Correlation Coefficient Matrix...")
        DataLoader.visualize_correlation_matrix(
            df,
            save_path='outputs/plots/eda/correlation_matrix.png'
        )
        
        # Step 6: Feature Selection for CVD
        if verbose:
            print("\n[6/7] Performing feature selection for CVD prediction...")
        
        feature_cols = ['age', 'height', 'weight', 'bmi', 'gender', 'ap_hi', 'ap_lo',
                       'cholesterol', 'gluc', 'smoke', 'alco', 'active']
        
        X_cvd_full = df[feature_cols]
        y_cvd = df['cardio']
        
        self.feature_selector_cvd = FeatureSelector(n_features_relief=len(feature_cols), 
                                                    random_state=self.random_state)
        X_cvd = self.feature_selector_cvd.fit_transform(X_cvd_full, y_cvd, verbose=verbose)
        
        # Visualize and save
        self.feature_selector_cvd.visualize_selection_process(
            save_path='outputs/plots/eda/feature_selection_cvd.png'
        )
        self.feature_selector_cvd.save('models/feature_selector_cvd.pkl')
        self.feature_selector_cvd.save_report('outputs/reports/03_feature_selection_cvd.txt')
        
        # Step 7: Feature Selection for HT
        if verbose:
            print("\n[7/7] Performing feature selection for HT prediction...")
        
        # For HT, exclude blood pressure features (used to derive target)
        feature_cols_ht = ['age', 'height', 'weight', 'bmi', 'gender',
                          'cholesterol', 'gluc', 'smoke', 'alco', 'active']
        
        X_ht_full = df[feature_cols_ht]
        y_ht = df['ht']
        
        self.feature_selector_ht = FeatureSelector(n_features_relief=len(feature_cols_ht), 
                                                   random_state=self.random_state)
        X_ht = self.feature_selector_ht.fit_transform(X_ht_full, y_ht, verbose=verbose)
        
        # Visualize and save
        self.feature_selector_ht.visualize_selection_process(
            save_path='outputs/plots/eda/feature_selection_ht.png'
        )
        self.feature_selector_ht.save('models/feature_selector_ht.pkl')
        self.feature_selector_ht.save_report('outputs/reports/03_feature_selection_ht.txt')
        
        # Save preprocessed data
        if save_preprocessed:
            df.to_csv('outputs/preprocessed_data.csv', index=False)
            X_cvd.to_csv('outputs/X_cvd_selected.csv', index=False)
            X_ht.to_csv('outputs/X_ht_selected.csv', index=False)
            
            if verbose:
                print("\n✓ Preprocessed data saved to outputs/")
        
        if verbose:
            print("\n" + "="*80)
            print("PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY")
            print("="*80)
            print(f"\nFinal dataset shape: {df.shape}")
            print(f"CVD features selected: {X_cvd.shape[1]}")
            print(f"HT features selected: {X_ht.shape[1]}")
            print("\n" + "="*80 + "\n")
        
        return df, X_cvd, X_ht


def main():
    """
    Run the complete preprocessing pipeline
    """
    pipeline = PreprocessingPipeline(random_state=42)
    
    df, X_cvd, X_ht = pipeline.run_full_pipeline(
        data_path='data/CVD&HT_DataSet.csv',
        save_preprocessed=True,
        verbose=True
    )
    
    print("\n✓ Preprocessing pipeline completed successfully!")
    print(f"\nProcessed data shape: {df.shape}")
    print(f"CVD feature matrix: {X_cvd.shape}")
    print(f"HT feature matrix: {X_ht.shape}")
    print(f"\nSelected CVD features: {list(X_cvd.columns)}")
    print(f"Selected HT features: {list(X_ht.columns)}")


if __name__ == "__main__":
    main()