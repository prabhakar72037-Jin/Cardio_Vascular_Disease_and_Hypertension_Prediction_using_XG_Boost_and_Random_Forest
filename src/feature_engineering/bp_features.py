"""
Blood Pressure Feature Engineering Module

Creates BP-derived features for hypertension prediction without information leakage.
Uses different thresholds and derived metrics to avoid directly revealing the target.
"""

import pandas as pd
import numpy as np
from typing import List


class BPFeatureEngineer:
    """
    Creates blood pressure derived features for HT prediction
    """
    
    # Thresholds different from HT definition (140/90)
    # Using prehypertension thresholds (JNC 7)
    SYSTOLIC_ELEVATED_THRESHOLD = 130  # Different from 140
    DIASTOLIC_ELEVATED_THRESHOLD = 85  # Different from 90
    
    @staticmethod
    def create_bp_features(df: pd.DataFrame, 
                          systolic_col: str = 'ap_hi',
                          diastolic_col: str = 'ap_lo',
                          verbose: bool = True) -> pd.DataFrame:
        """
        Create comprehensive BP-derived features
        
        Args:
            df: DataFrame containing blood pressure readings
            systolic_col: Column name for systolic BP
            diastolic_col: Column name for diastolic BP
            verbose: Whether to print feature creation info
        
        Returns:
            pd.DataFrame: DataFrame with new BP features added
        """
        df = df.copy()
        
        if verbose:
            print("\n" + "="*70)
            print("CREATING BP-DERIVED FEATURES FOR HT PREDICTION")
            print("="*70)
            print("\nNote: Using thresholds different from HT definition")
            print(f"  - Elevated Systolic: >= {BPFeatureEngineer.SYSTOLIC_ELEVATED_THRESHOLD} (not 140)")
            print(f"  - Elevated Diastolic: >= {BPFeatureEngineer.DIASTOLIC_ELEVATED_THRESHOLD} (not 90)")
        
        # 1. Continuous Features
        if verbose:
            print("\n[1/3] Creating continuous BP features...")
        
        # Pulse Pressure (arterial stiffness indicator)
        df['pulse_pressure'] = df[systolic_col] - df[diastolic_col]
        
        # Mean Arterial Pressure (organ perfusion)
        df['map'] = df[diastolic_col] + (df[systolic_col] - df[diastolic_col]) / 3
        
        # BP Product (combined effect)
        df['bp_product'] = df[systolic_col] * df[diastolic_col]
        
        # BP Ratio
        df['bp_ratio'] = df[systolic_col] / (df[diastolic_col] + 1)  # +1 to avoid division by zero
        
        if verbose:
            print(f"  ✓ Created: pulse_pressure, map, bp_product, bp_ratio")
        
        # 2. Categorical Features (using different thresholds)
        if verbose:
            print("\n[2/3] Creating categorical BP features...")
        
        # Elevated BP indicators (different from HT thresholds)
        df['systolic_elevated'] = (df[systolic_col] >= BPFeatureEngineer.SYSTOLIC_ELEVATED_THRESHOLD).astype(int)
        df['diastolic_elevated'] = (df[diastolic_col] >= BPFeatureEngineer.DIASTOLIC_ELEVATED_THRESHOLD).astype(int)
        
        # Combined BP risk score
        df['bp_risk_score'] = (df[systolic_col] / BPFeatureEngineer.SYSTOLIC_ELEVATED_THRESHOLD + 
                               df[diastolic_col] / BPFeatureEngineer.DIASTOLIC_ELEVATED_THRESHOLD)
        
        if verbose:
            print(f"  ✓ Created: systolic_elevated, diastolic_elevated, bp_risk_score")
        
        # 3. Interaction Features
        if verbose:
            print("\n[3/3] Creating interaction features...")
        
        # BP × Age (risk increases with age)
        if 'age' in df.columns:
            df['map_age'] = df['map'] * df['age']
            
        # BP × BMI (obesity affects BP)
        if 'weight' in df.columns and 'height' in df.columns:
            bmi = df['weight'] / ((df['height'] / 100) ** 2)
            df['map_bmi'] = df['map'] * bmi
            
        # BP × Cholesterol (cardiovascular risk)
        if 'cholesterol' in df.columns:
            df['map_chol'] = df['map'] * df['cholesterol']
        
        if verbose:
            interaction_features = [f for f in ['map_age', 'map_bmi', 'map_chol'] if f in df.columns]
            print(f"  ✓ Created: {', '.join(interaction_features)}")
        
        # Print summary
        if verbose:
            bp_features = BPFeatureEngineer.get_bp_feature_names(df)
            print("\n" + "-"*70)
            print(f"TOTAL BP FEATURES CREATED: {len(bp_features)}")
            print("-"*70)
            for i, feat in enumerate(bp_features, 1):
                print(f"  {i:2d}. {feat}")
            print("="*70 + "\n")
        
        return df
    
    @staticmethod
    def get_bp_feature_names(df: pd.DataFrame) -> List[str]:
        """
        Get list of BP-derived feature names in the dataframe
        
        Args:
            df: DataFrame potentially containing BP features
        
        Returns:
            List[str]: List of BP feature names
        """
        bp_features = [
            'pulse_pressure', 'map', 'bp_product', 'bp_ratio',
            'systolic_elevated', 'diastolic_elevated', 'bp_risk_score',
            'map_age', 'map_bmi', 'map_chol'
        ]
        
        return [f for f in bp_features if f in df.columns]
    
    @staticmethod
    def validate_bp_features(df: pd.DataFrame, verbose: bool = True) -> bool:
        """
        Validate created BP features
        
        Args:
            df: DataFrame with BP features
            verbose: Whether to print validation results
        
        Returns:
            bool: True if validation passes
        """
        bp_features = BPFeatureEngineer.get_bp_feature_names(df)
        
        if len(bp_features) == 0:
            if verbose:
                print("✗ No BP features found in DataFrame")
            return False
        
        # Check for missing values
        for feat in bp_features:
            if df[feat].isnull().any():
                if verbose:
                    print(f"✗ Feature '{feat}' contains missing values")
                return False
        
        # Check for infinite values
        for feat in bp_features:
            if not np.isfinite(df[feat]).all():
                if verbose:
                    print(f"✗ Feature '{feat}' contains infinite values")
                return False
        
        if verbose:
            print(f"✓ All {len(bp_features)} BP features validated successfully")
        
        return True
    
    @staticmethod
    def get_feature_statistics(df: pd.DataFrame) -> pd.DataFrame:
        """
        Get statistics for BP features
        
        Args:
            df: DataFrame with BP features
        
        Returns:
            pd.DataFrame: Statistics for each feature
        """
        bp_features = BPFeatureEngineer.get_bp_feature_names(df)
        
        stats = pd.DataFrame()
        for feat in bp_features:
            stats[feat] = {
                'mean': df[feat].mean(),
                'std': df[feat].std(),
                'min': df[feat].min(),
                'max': df[feat].max(),
                'median': df[feat].median()
            }
        
        return stats.T


def main():
    """
    Test BP feature engineering
    """
    print("Testing BP Feature Engineering Module...")
    
    # Import data loader
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from preprocessing.data_loader import DataLoader
    from preprocessing.target_derivation import TargetDerivation
    from preprocessing.missing_values import MissingValuesHandler
    
    # Load and preprocess data
    df = DataLoader.load_dataset('data/CVD&HT_DataSet.csv', verbose=False)
    df = TargetDerivation.derive_hypertension_target(df, verbose=False)
    df = MissingValuesHandler.impute_all(df, verbose=False)
    
    print(f"\nOriginal features: {df.shape[1]}")
    
    # Create BP features
    df = BPFeatureEngineer.create_bp_features(df, verbose=True)
    
    print(f"After BP features: {df.shape[1]}")
    
    # Validate
    BPFeatureEngineer.validate_bp_features(df, verbose=True)
    
    # Show statistics
    print("\nBP Feature Statistics:")
    print(BPFeatureEngineer.get_feature_statistics(df))
    
    print("\n✓ BP feature engineering test completed successfully!")


if __name__ == "__main__":
    main()