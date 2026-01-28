"""
Outlier Detection and Treatment Module

Detects and treats outliers using IQR method with boxplot visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
import os
import warnings

warnings.filterwarnings('ignore')


class OutlierTreatment:
    """
    Handles outlier detection and treatment using IQR method
    """
    
    @staticmethod
    def detect_outliers_iqr(df: pd.DataFrame, 
                           column: str,
                           multiplier: float = 1.5) -> Tuple[pd.Series, float, float]:
        """
        Detect outliers using IQR method
        
        Args:
            df: DataFrame containing the column
            column: Column name to check for outliers
            multiplier: IQR multiplier (default: 1.5)
        
        Returns:
            tuple: (outlier_mask, lower_bound, upper_bound)
        """
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        outlier_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
        
        return outlier_mask, lower_bound, upper_bound
    
    @staticmethod
    def analyze_outliers(df: pd.DataFrame,
                        columns: List[str] = None,
                        multiplier: float = 1.5,
                        verbose: bool = True) -> Dict[str, Any]:
        """
        Analyze outliers in specified columns
        
        Args:
            df: DataFrame to analyze
            columns: List of columns to check (None = all numerical)
            multiplier: IQR multiplier
            verbose: Whether to print analysis
        
        Returns:
            dict: Outlier analysis for each column
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        analysis = {}
        
        for col in columns:
            outlier_mask, lower_bound, upper_bound = OutlierTreatment.detect_outliers_iqr(
                df, col, multiplier
            )
            
            outlier_count = outlier_mask.sum()
            outlier_percentage = (outlier_count / len(df)) * 100
            
            analysis[col] = {
                'outlier_count': outlier_count,
                'outlier_percentage': outlier_percentage,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'min_value': df[col].min(),
                'max_value': df[col].max(),
                'Q1': df[col].quantile(0.25),
                'median': df[col].median(),
                'Q3': df[col].quantile(0.75),
                'outliers_below': (df[col] < lower_bound).sum(),
                'outliers_above': (df[col] > upper_bound).sum(),
            }
        
        if verbose:
            OutlierTreatment.print_outlier_analysis(analysis)
        
        return analysis
    
    @staticmethod
    def print_outlier_analysis(analysis: Dict[str, Any]) -> None:
        """
        Print outlier analysis results
        
        Args:
            analysis: Outlier analysis dictionary
        """
        print("\n" + "="*80)
        print("OUTLIER ANALYSIS (IQR Method)")
        print("="*80)
        
        total_outliers = sum(info['outlier_count'] for info in analysis.values())
        print(f"\nTotal Outliers Found: {total_outliers:,}")
        
        print(f"\n{'Column':<15} {'Outliers':<12} {'%':<8} {'Below':<10} {'Above':<10} {'Range':<20}")
        print("-"*80)
        
        for col, info in analysis.items():
            range_str = f"[{info['lower_bound']:.1f}, {info['upper_bound']:.1f}]"
            print(f"{col:<15} {info['outlier_count']:<12,} "
                  f"{info['outlier_percentage']:<8.2f} "
                  f"{info['outliers_below']:<10,} "
                  f"{info['outliers_above']:<10,} "
                  f"{range_str:<20}")
        
        print("\n" + "="*80 + "\n")
    
    @staticmethod
    def visualize_outliers(df: pd.DataFrame,
                          columns: List[str] = None,
                          save_dir: str = None,
                          multiplier: float = 1.5) -> None:
        """
        Create boxplots to visualize outliers
        
        Args:
            df: DataFrame to visualize
            columns: List of columns to visualize (None = all numerical)
            save_dir: Directory to save plots
            multiplier: IQR multiplier for outlier detection
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Create figure with subplots
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
        if n_rows * n_cols == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for idx, col in enumerate(columns):
            ax = axes[idx]
            
            # Create boxplot
            bp = ax.boxplot(df[col].dropna(), vert=True, patch_artist=True,
                           boxprops=dict(facecolor='lightblue', alpha=0.7),
                           medianprops=dict(color='red', linewidth=2),
                           whiskerprops=dict(color='blue', linewidth=1.5),
                           capprops=dict(color='blue', linewidth=1.5))
            
            # Get outlier information
            outlier_mask, lower_bound, upper_bound = OutlierTreatment.detect_outliers_iqr(
                df, col, multiplier
            )
            outlier_count = outlier_mask.sum()
            outlier_pct = (outlier_count / len(df)) * 100
            
            ax.set_title(f'{col}\nOutliers: {outlier_count:,} ({outlier_pct:.2f}%)',
                        fontsize=12, fontweight='bold')
            ax.set_ylabel('Value', fontsize=10)
            ax.grid(axis='y', alpha=0.3)
            
            # Add statistics text
            stats_text = f'Min: {df[col].min():.1f}\n'
            stats_text += f'Q1: {df[col].quantile(0.25):.1f}\n'
            stats_text += f'Median: {df[col].median():.1f}\n'
            stats_text += f'Q3: {df[col].quantile(0.75):.1f}\n'
            stats_text += f'Max: {df[col].max():.1f}'
            
            ax.text(0.98, 0.98, stats_text,
                   transform=ax.transAxes,
                   verticalalignment='top',
                   horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                   fontsize=8)
        
        # Hide empty subplots
        for idx in range(len(columns), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            filepath = os.path.join(save_dir, 'outliers_boxplots.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"\nBoxplots saved to: {filepath}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def treat_outliers(df: pd.DataFrame,
                      columns: List[str] = None,
                      method: str = 'median',
                      multiplier: float = 1.5,
                      verbose: bool = True) -> pd.DataFrame:
        """
        Treat outliers by replacing with median or mean
        
        Args:
            df: DataFrame to treat
            columns: List of columns to treat (None = all numerical)
            method: Treatment method ('median' or 'mean')
            multiplier: IQR multiplier for detection
            verbose: Whether to print treatment info
        
        Returns:
            pd.DataFrame: DataFrame with treated outliers
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if verbose:
            print("\n" + "="*70)
            print(f"OUTLIER TREATMENT (Method: {method.upper()})")
            print("="*70)
        
        treatment_stats = {}
        
        for col in columns:
            # Detect outliers
            outlier_mask, lower_bound, upper_bound = OutlierTreatment.detect_outliers_iqr(
                df, col, multiplier
            )
            
            outlier_count = outlier_mask.sum()
            
            if outlier_count > 0:
                # Calculate replacement value
                if method == 'median':
                    replacement_value = df[col].median()
                elif method == 'mean':
                    replacement_value = df[col].mean()
                else:
                    raise ValueError(f"Unknown method: {method}")
                
                # Store original outlier values
                original_outliers = df.loc[outlier_mask, col].values
                
                # Replace outliers
                df.loc[outlier_mask, col] = replacement_value
                
                treatment_stats[col] = {
                    'outliers_treated': outlier_count,
                    'replacement_value': replacement_value,
                    'original_min': original_outliers.min(),
                    'original_max': original_outliers.max(),
                }
                
                if verbose:
                    print(f"\n{col}:")
                    print(f"  - Outliers treated: {outlier_count:,}")
                    print(f"  - Replacement value ({method}): {replacement_value:.2f}")
                    print(f"  - Original range: [{original_outliers.min():.2f}, {original_outliers.max():.2f}]")
        
        if verbose:
            total_treated = sum(stats['outliers_treated'] for stats in treatment_stats.values())
            print(f"\n{'='*70}")
            print(f"Total outliers treated: {total_treated:,}")
            print(f"{'='*70}\n")
        
        return df
    
    @staticmethod
    def create_before_after_comparison(df_before: pd.DataFrame,
                                      df_after: pd.DataFrame,
                                      columns: List[str] = None,
                                      save_dir: str = None) -> None:
        """
        Create before/after comparison plots
        
        Args:
            df_before: DataFrame before treatment
            df_after: DataFrame after treatment
            columns: Columns to compare
            save_dir: Directory to save plots
        """
        if columns is None:
            columns = df_before.select_dtypes(include=[np.number]).columns.tolist()
        
        n_cols = min(2, len(columns))
        n_rows = len(columns)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, col in enumerate(columns):
            # Before treatment
            ax1 = axes[idx, 0]
            ax1.boxplot(df_before[col].dropna(), vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightcoral', alpha=0.7))
            ax1.set_title(f'{col} - Before Treatment', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Value', fontsize=10)
            ax1.grid(axis='y', alpha=0.3)
            
            # After treatment
            ax2 = axes[idx, 1]
            ax2.boxplot(df_after[col].dropna(), vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightgreen', alpha=0.7))
            ax2.set_title(f'{col} - After Treatment', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Value', fontsize=10)
            ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            filepath = os.path.join(save_dir, 'outliers_before_after.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"\nBefore/After comparison saved to: {filepath}")
            plt.close()
        else:
            plt.show()


def main():
    """
    Test the outlier treatment module
    """
    print("Testing Outlier Treatment Module...")
    
    # Import required modules
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from preprocessing.data_loader import DataLoader
    
    # Load dataset
    df = DataLoader.load_dataset('data/CVD&HT_DataSet.csv', verbose=False)
    
    # Analyze outliers
    numerical_cols = ['age', 'height', 'weight', 'ap_hi', 'ap_lo']
    analysis = OutlierTreatment.analyze_outliers(df, columns=numerical_cols, verbose=True)
    
    # Visualize outliers
    OutlierTreatment.visualize_outliers(
        df, 
        columns=numerical_cols,
        save_dir='outputs/plots/outliers'
    )
    
    # Make a copy for comparison
    df_before = df.copy()
    
    # Treat outliers
    df_after = OutlierTreatment.treat_outliers(
        df, 
        columns=numerical_cols,
        method='median',
        verbose=True
    )
    
    # Create before/after comparison
    OutlierTreatment.create_before_after_comparison(
        df_before,
        df_after,
        columns=numerical_cols,
        save_dir='outputs/plots/outliers'
    )
    
    print("\n✓ Outlier treatment test completed successfully!")


if __name__ == "__main__":
    main()