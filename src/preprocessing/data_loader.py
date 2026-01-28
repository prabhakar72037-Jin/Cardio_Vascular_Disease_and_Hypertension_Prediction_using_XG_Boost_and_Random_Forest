"""
Data Loader Module

Loads and validates the CVD dataset from CSV file.
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


class DataLoader:
    """
    Handles loading and initial validation of CVD dataset
    """
    
    REQUIRED_COLUMNS = [
        'age', 'height', 'weight', 'gender',
        'ap_hi', 'ap_lo', 'cholesterol', 'gluc',
        'smoke', 'alco', 'active', 'cardio'
    ]
    
    NUMERICAL_COLUMNS = ['age', 'height', 'weight', 'ap_hi', 'ap_lo']
    CATEGORICAL_COLUMNS = ['gender', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio']
    
    @staticmethod
    def load_dataset(filepath: str, verbose: bool = True) -> pd.DataFrame:
        """
        Load CSV dataset and perform initial validation
        
        Args:
            filepath: Path to CSV file
            verbose: Whether to print loading information
        
        Returns:
            pd.DataFrame: Loaded dataset
        
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If required columns are missing
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset not found at: {filepath}")
        
        if verbose:
            print(f"\nLoading dataset from: {filepath}")
        
        # Load CSV (semicolon-delimited)
        df = pd.read_csv(filepath, sep=';')
        
        if verbose:
            print(f"Dataset loaded successfully!")
            print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        # Validate columns
        DataLoader.validate_columns(df, verbose=verbose)
        
        # Initial data summary
        if verbose:
            DataLoader.print_data_summary(df)
        
        return df
    
    @staticmethod
    def validate_columns(df: pd.DataFrame, verbose: bool = True) -> None:
        """
        Validate that all required columns are present
        
        Args:
            df: DataFrame to validate
            verbose: Whether to print validation info
        
        Raises:
            ValueError: If required columns are missing
        """
        missing_cols = set(DataLoader.REQUIRED_COLUMNS) - set(df.columns)
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        if verbose:
            print(f"\n✓ All {len(DataLoader.REQUIRED_COLUMNS)} required columns present")
    
    @staticmethod
    def print_data_summary(df: pd.DataFrame) -> None:
        """
        Print comprehensive data summary
        
        Args:
            df: DataFrame to summarize
        """
        print("\n" + "="*70)
        print("DATA SUMMARY")
        print("="*70)
        
        # Basic info
        print(f"\nDataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"\n⚠ Missing Values Found:")
            for col in missing[missing > 0].index:
                print(f"  - {col}: {missing[col]:,} ({missing[col]/len(df)*100:.2f}%)")
        else:
            print("\n✓ No missing values found")
        
        # Data types
        print("\nData Types:")
        print(df.dtypes.value_counts())
        
        # Target variable distribution
        if 'cardio' in df.columns:
            print("\nTarget Variable (cardio) Distribution:")
            cardio_dist = df['cardio'].value_counts()
            print(f"  - No CVD (0): {cardio_dist.get(0, 0):,} ({cardio_dist.get(0, 0)/len(df)*100:.2f}%)")
            print(f"  - CVD (1): {cardio_dist.get(1, 0):,} ({cardio_dist.get(1, 0)/len(df)*100:.2f}%)")
        
        # Basic statistics for numerical columns
        print("\nNumerical Features Statistics:")
        print(df[DataLoader.NUMERICAL_COLUMNS].describe().round(2))
        
        # Categorical features distribution
        print("\nCategorical Features Value Counts:")
        for col in DataLoader.CATEGORICAL_COLUMNS:
            if col in df.columns:
                print(f"\n{col}:")
                print(df[col].value_counts().sort_index())
        
        print("\n" + "="*70 + "\n")
    
    @staticmethod
    def get_data_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive data quality report
        
        Args:
            df: DataFrame to analyze
        
        Returns:
            dict: Data quality metrics
        """
        report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'memory_mb': df.memory_usage(deep=True).sum() / 1024**2,
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'data_types': df.dtypes.astype(str).to_dict(),
        }
        
        # Numerical columns statistics
        report['numerical_stats'] = {}
        for col in DataLoader.NUMERICAL_COLUMNS:
            if col in df.columns:
                report['numerical_stats'][col] = {
                    'mean': float(df[col].mean()),
                    'median': float(df[col].median()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max()),
                    'zeros': int((df[col] == 0).sum()),
                    'negatives': int((df[col] < 0).sum()),
                }
        
        # Categorical columns distribution
        report['categorical_distribution'] = {}
        for col in DataLoader.CATEGORICAL_COLUMNS:
            if col in df.columns:
                report['categorical_distribution'][col] = df[col].value_counts().to_dict()
        
        return report
    
    @staticmethod
    def save_data_quality_report(report: Dict[str, Any], output_path: str) -> None:
        """
        Save data quality report to text file
        
        Args:
            report: Data quality report dictionary
            output_path: Path to save the report
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("DATA QUALITY REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Total Rows: {report['total_rows']:,}\n")
            f.write(f"Total Columns: {report['total_columns']}\n")
            f.write(f"Memory Usage: {report['memory_mb']:.2f} MB\n")
            f.write(f"Duplicate Rows: {report['duplicate_rows']:,}\n\n")
            
            # Missing values
            f.write("Missing Values:\n")
            for col, count in report['missing_values'].items():
                if count > 0:
                    f.write(f"  - {col}: {count:,} ({report['missing_percentage'][col]:.2f}%)\n")
            
            # Numerical stats
            f.write("\n" + "="*70 + "\n")
            f.write("NUMERICAL FEATURES STATISTICS\n")
            f.write("="*70 + "\n\n")
            for col, stats in report['numerical_stats'].items():
                f.write(f"{col}:\n")
                for key, value in stats.items():
                    f.write(f"  {key}: {value:.2f}\n")
                f.write("\n")
            
            # Categorical distribution
            f.write("="*70 + "\n")
            f.write("CATEGORICAL FEATURES DISTRIBUTION\n")
            f.write("="*70 + "\n\n")
            for col, dist in report['categorical_distribution'].items():
                f.write(f"{col}:\n")
                for value, count in sorted(dist.items()):
                    f.write(f"  {value}: {count:,}\n")
                f.write("\n")
        
        print(f"Data quality report saved to: {output_path}")
    
    @staticmethod
    def visualize_correlation_matrix(df: pd.DataFrame,
                                     save_path: str = None,
                                     figsize: Tuple[int, int] = (12, 10)) -> None:
        """
        Create correlation coefficient matrix heatmap for EDA
        
        Args:
            df: DataFrame to analyze
            save_path: Path to save the visualization
            figsize: Figure size (width, height)
        """
        # Select numerical columns for correlation
        numerical_cols = [col for col in DataLoader.NUMERICAL_COLUMNS if col in df.columns]
        
        # Calculate correlation matrix
        corr_matrix = df[numerical_cols].corr()
        
        # Create figure
        plt.figure(figsize=figsize)
        
        # Create heatmap
        sns.heatmap(corr_matrix,
                   annot=True,  # Show correlation values
                   fmt='.2f',   # Format to 2 decimal places
                   cmap='coolwarm',  # Color scheme
                   center=0,    # Center colormap at 0
                   square=True,  # Make cells square
                   linewidths=0.5,  # Add gridlines
                   cbar_kws={'label': 'Correlation Coefficient'})
        
        plt.title('Correlation Coefficient Matrix\n(Pearson Correlation)',
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Features', fontsize=12, fontweight='bold')
        plt.ylabel('Features', fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nCorrelation matrix saved to: {save_path}")
            plt.close()
        else:
            plt.show()


def main():
    """
    Test the data loader
    """
    print("Testing Data Loader...")
    
    # Load dataset
    df = DataLoader.load_dataset('data/CVD&HT_DataSet.csv', verbose=True)
    
    # Generate quality report
    report = DataLoader.get_data_quality_report(df)
    
    # Save report
    DataLoader.save_data_quality_report(report, 'outputs/reports/data_quality_report.txt')
    
    print("\n✓ Data loader test completed successfully!")


if __name__ == "__main__":
    main()