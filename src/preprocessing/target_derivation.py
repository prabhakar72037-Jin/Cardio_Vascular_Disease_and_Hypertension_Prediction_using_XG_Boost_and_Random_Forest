"""
Target Variable Derivation Module

Creates the Hypertension (HT) target variable based on blood pressure readings.
HT = 1 if (Systolic BP >= 140) OR (Diastolic BP >= 90), else 0
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple
import os
import warnings

warnings.filterwarnings('ignore')


class TargetDerivation:
    """
    Handles derivation of Hypertension target variable
    """
    
    # Medical thresholds (JNC 7/8 Guidelines)
    SYSTOLIC_THRESHOLD = 140  # mmHg
    DIASTOLIC_THRESHOLD = 90  # mmHg
    
    @staticmethod
    def derive_hypertension_target(df: pd.DataFrame, 
                                   systolic_col: str = 'ap_hi',
                                   diastolic_col: str = 'ap_lo',
                                   target_col: str = 'ht',
                                   verbose: bool = True) -> pd.DataFrame:
        """
        Derive Hypertension target variable from blood pressure readings
        
        Args:
            df: DataFrame containing blood pressure data
            systolic_col: Column name for systolic blood pressure
            diastolic_col: Column name for diastolic blood pressure
            target_col: Name for the new target column
            verbose: Whether to print derivation information
        
        Returns:
            pd.DataFrame: DataFrame with new HT target column
        
        Raises:
            ValueError: If required columns are missing
        """
        if systolic_col not in df.columns or diastolic_col not in df.columns:
            raise ValueError(f"Required columns {systolic_col} and {diastolic_col} not found in DataFrame")
        
        # Create a copy to avoid modifying original
        df = df.copy()
        
        if verbose:
            print("\n" + "="*70)
            print("DERIVING HYPERTENSION TARGET VARIABLE")
            print("="*70)
            print(f"\nMedical Thresholds (JNC 7/8 Guidelines):")
            print(f"  - Systolic BP: >= {TargetDerivation.SYSTOLIC_THRESHOLD} mmHg")
            print(f"  - Diastolic BP: >= {TargetDerivation.DIASTOLIC_THRESHOLD} mmHg")
            print(f"\nLogic: HT = 1 if (Systolic >= {TargetDerivation.SYSTOLIC_THRESHOLD}) OR (Diastolic >= {TargetDerivation.DIASTOLIC_THRESHOLD})")
        
        # Derive HT target
        df[target_col] = (
            (df[systolic_col] >= TargetDerivation.SYSTOLIC_THRESHOLD) | 
            (df[diastolic_col] >= TargetDerivation.DIASTOLIC_THRESHOLD)
        ).astype(int)
        
        if verbose:
            TargetDerivation.print_target_statistics(df, target_col, systolic_col, diastolic_col)
        
        return df
    
    @staticmethod
    def print_target_statistics(df: pd.DataFrame, 
                                target_col: str,
                                systolic_col: str,
                                diastolic_col: str) -> None:
        """
        Print statistics about the derived target variable
        
        Args:
            df: DataFrame with derived target
            target_col: Name of target column
            systolic_col: Name of systolic BP column
            diastolic_col: Name of diastolic BP column
        """
        print("\n" + "-"*70)
        print("TARGET VARIABLE STATISTICS")
        print("-"*70)
        
        # Overall distribution
        ht_dist = df[target_col].value_counts().sort_index()
        total = len(df)
        
        print(f"\nTotal Samples: {total:,}")
        print(f"\nHypertension Distribution:")
        print(f"  - No HT (0): {ht_dist.get(0, 0):,} ({ht_dist.get(0, 0)/total*100:.2f}%)")
        print(f"  - HT (1):    {ht_dist.get(1, 0):,} ({ht_dist.get(1, 0)/total*100:.2f}%)")
        
        # Class balance
        balance_ratio = ht_dist.get(1, 0) / ht_dist.get(0, 1) if ht_dist.get(0, 0) > 0 else 0
        print(f"\nClass Balance Ratio (HT/No-HT): {balance_ratio:.3f}")
        
        # BP statistics by HT status
        print(f"\nBlood Pressure Statistics by HT Status:")
        print(f"\n{'Metric':<20} {'No HT (0)':<15} {'HT (1)':<15}")
        print("-"*50)
        
        for col, name in [(systolic_col, 'Systolic BP'), (diastolic_col, 'Diastolic BP')]:
            no_ht_mean = df[df[target_col] == 0][col].mean()
            ht_mean = df[df[target_col] == 1][col].mean()
            print(f"{name + ' (mean)':<20} {no_ht_mean:<15.2f} {ht_mean:<15.2f}")
        
        # Breakdown by condition
        systolic_only = ((df[systolic_col] >= TargetDerivation.SYSTOLIC_THRESHOLD) & 
                        (df[diastolic_col] < TargetDerivation.DIASTOLIC_THRESHOLD)).sum()
        diastolic_only = ((df[systolic_col] < TargetDerivation.SYSTOLIC_THRESHOLD) & 
                         (df[diastolic_col] >= TargetDerivation.DIASTOLIC_THRESHOLD)).sum()
        both = ((df[systolic_col] >= TargetDerivation.SYSTOLIC_THRESHOLD) & 
               (df[diastolic_col] >= TargetDerivation.DIASTOLIC_THRESHOLD)).sum()
        
        print(f"\nHypertension Classification Breakdown:")
        print(f"  - Systolic only:  {systolic_only:,} ({systolic_only/total*100:.2f}%)")
        print(f"  - Diastolic only: {diastolic_only:,} ({diastolic_only/total*100:.2f}%)")
        print(f"  - Both:           {both:,} ({both/total*100:.2f}%)")
        
        print("\n" + "="*70 + "\n")
    
    @staticmethod
    def visualize_target_derivation(df: pd.DataFrame,
                                    systolic_col: str = 'ap_hi',
                                    diastolic_col: str = 'ap_lo',
                                    target_col: str = 'ht',
                                    save_path: str = None) -> None:
        """
        Create visualizations for target variable derivation
        
        Args:
            df: DataFrame with target variable
            systolic_col: Name of systolic BP column
            diastolic_col: Name of diastolic BP column
            target_col: Name of target column
            save_path: Path to save the figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Distribution of HT
        ax1 = axes[0, 0]
        ht_counts = df[target_col].value_counts().sort_index()
        colors = ['#2ecc71', '#e74c3c']
        ax1.bar(ht_counts.index, ht_counts.values, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Hypertension Status', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax1.set_title('Hypertension Distribution', fontsize=14, fontweight='bold')
        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(['No HT', 'HT'])
        ax1.grid(axis='y', alpha=0.3)
        
        # Add percentage labels
        for i, v in enumerate(ht_counts.values):
            percentage = v / len(df) * 100
            ax1.text(i, v, f'{v:,}\n({percentage:.1f}%)', 
                    ha='center', va='bottom', fontweight='bold')
        
        # 2. BP Scatter Plot
        ax2 = axes[0, 1]
        scatter = ax2.scatter(df[systolic_col], df[diastolic_col], 
                            c=df[target_col], cmap='RdYlGn_r', 
                            alpha=0.5, s=10, edgecolors='none')
        ax2.axvline(TargetDerivation.SYSTOLIC_THRESHOLD, color='red', 
                   linestyle='--', linewidth=2, label=f'Systolic Threshold ({TargetDerivation.SYSTOLIC_THRESHOLD})')
        ax2.axhline(TargetDerivation.DIASTOLIC_THRESHOLD, color='red', 
                   linestyle='--', linewidth=2, label=f'Diastolic Threshold ({TargetDerivation.DIASTOLIC_THRESHOLD})')
        ax2.set_xlabel('Systolic BP (mmHg)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Diastolic BP (mmHg)', fontsize=12, fontweight='bold')
        ax2.set_title('Blood Pressure Distribution with HT Thresholds', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)
        plt.colorbar(scatter, ax=ax2, label='HT Status')
        
        # 3. Systolic BP Distribution by HT
        ax3 = axes[1, 0]
        df[df[target_col] == 0][systolic_col].hist(bins=50, alpha=0.6, 
                                                    color='green', label='No HT', ax=ax3)
        df[df[target_col] == 1][systolic_col].hist(bins=50, alpha=0.6, 
                                                    color='red', label='HT', ax=ax3)
        ax3.axvline(TargetDerivation.SYSTOLIC_THRESHOLD, color='black', 
                   linestyle='--', linewidth=2)
        ax3.set_xlabel('Systolic BP (mmHg)', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax3.set_title('Systolic BP Distribution by HT Status', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(alpha=0.3)
        
        # 4. Diastolic BP Distribution by HT
        ax4 = axes[1, 1]
        df[df[target_col] == 0][diastolic_col].hist(bins=50, alpha=0.6, 
                                                     color='green', label='No HT', ax=ax4)
        df[df[target_col] == 1][diastolic_col].hist(bins=50, alpha=0.6, 
                                                     color='red', label='HT', ax=ax4)
        ax4.axvline(TargetDerivation.DIASTOLIC_THRESHOLD, color='black', 
                   linestyle='--', linewidth=2)
        ax4.set_xlabel('Diastolic BP (mmHg)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax4.set_title('Diastolic BP Distribution by HT Status', fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nVisualization saved to: {save_path}")
        
        plt.close()
    
    @staticmethod
    def validate_target(df: pd.DataFrame, target_col: str = 'ht') -> bool:
        """
        Validate the derived target variable
        
        Args:
            df: DataFrame with target variable
            target_col: Name of target column
        
        Returns:
            bool: True if validation passes
        """
        if target_col not in df.columns:
            print(f"✗ Target column '{target_col}' not found")
            return False
        
        # Check values are binary
        unique_vals = df[target_col].unique()
        if not set(unique_vals).issubset({0, 1}):
            print(f"✗ Target column contains non-binary values: {unique_vals}")
            return False
        
        # Check for missing values
        if df[target_col].isnull().any():
            print(f"✗ Target column contains missing values")
            return False
        
        print(f"✓ Target variable '{target_col}' validation passed")
        return True


def main():
    """
    Test the target derivation module
    """
    print("Testing Target Derivation Module...")
    
    # Import data loader
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from preprocessing.data_loader import DataLoader
    
    # Load dataset
    df = DataLoader.load_dataset('data/CVD&HT_DataSet.csv', verbose=False)
    
    # Derive HT target
    df = TargetDerivation.derive_hypertension_target(df, verbose=True)
    
    # Validate target
    TargetDerivation.validate_target(df, target_col='ht')
    
    # Create visualization
    TargetDerivation.visualize_target_derivation(
        df, 
        save_path='outputs/plots/eda/ht_target_derivation.png'
    )
    
    print("\n✓ Target derivation test completed successfully!")
    print(f"✓ Dataset now has {len(df.columns)} columns (including 'ht')")


if __name__ == "__main__":
    main()