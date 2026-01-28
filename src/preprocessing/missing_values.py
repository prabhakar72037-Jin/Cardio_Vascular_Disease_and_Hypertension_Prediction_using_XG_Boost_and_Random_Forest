"""
Missing Values Handler Module

Handles detection and imputation of missing values in the dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
import os
import warnings

warnings.filterwarnings('ignore')


class MissingValuesHandler:
    """
    Handles missing value detection and imputation
    """
    
    @staticmethod
    def analyze_missing_values(df: pd.DataFrame, verbose: bool = True) -> Dict[str, Any]:
        """
        Analyze missing values in the dataset
        
        Args:
            df: DataFrame to analyze
            verbose: Whether to print analysis
        
        Returns:
            dict: Missing values analysis
        """
        analysis = {
            'total_missing': df.isnull().sum().sum(),
            'missing_by_column': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'columns_with_missing': df.columns[df.isnull().any()].tolist(),
            'rows_with_missing': df.isnull().any(axis=1).sum(),
        }
        
        if verbose:
            MissingValuesHandler.print_missing_analysis(analysis, len(df))
        
        return analysis
    
    @staticmethod
    def print_missing_analysis(analysis: Dict[str, Any], total_rows: int) -> None:
        """
        Print missing values analysis
        
        Args:
            analysis: Missing values analysis dictionary
            total_rows: Total number of rows in dataset
        """
        print("\n" + "="*70)
        print("MISSING VALUES ANALYSIS")
        print("="*70)
        
        print(f"\nTotal Missing Values: {analysis['total_missing']:,}")
        print(f"Rows with Missing Values: {analysis['rows_with_missing']:,} "
              f"({analysis['rows_with_missing']/total_rows*100:.2f}%)")
        
        if analysis['columns_with_missing']:
            print(f"\nColumns with Missing Values ({len(analysis['columns_with_missing'])}):")
            print(f"{'Column':<20} {'Missing':<15} {'Percentage':<15}")
            print("-"*50)
            for col in analysis['columns_with_missing']:
                missing = analysis['missing_by_column'][col]
                pct = analysis['missing_percentage'][col]
                print(f"{col:<20} {missing:<15,} {pct:<15.2f}%")
        else:
            print("\n✓ No missing values found in the dataset!")
        
        print("\n" + "="*70 + "\n")
    
    @staticmethod
    def impute_numerical(df: pd.DataFrame, 
                        columns: List[str] = None,
                        strategy: str = 'median',
                        verbose: bool = True) -> pd.DataFrame:
        """
        Impute missing values in numerical columns
        
        Args:
            df: DataFrame to impute
            columns: List of columns to impute (None = all numerical with missing)
            strategy: Imputation strategy ('mean' or 'median')
            verbose: Whether to print imputation info
        
        Returns:
            pd.DataFrame: DataFrame with imputed values
        """
        df = df.copy()
        
        # Identify numerical columns with missing values
        if columns is None:
            numerical_cols = df.select_dtypes(include=[np.number]).columns
            columns = [col for col in numerical_cols if df[col].isnull().any()]
        
        if not columns:
            if verbose:
                print("No numerical columns with missing values to impute")
            return df
        
        if verbose:
            print(f"\nImputing numerical columns using '{strategy}' strategy...")
        
        imputation_stats = {}
        
        for col in columns:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                if strategy == 'median':
                    fill_value = df[col].median()
                elif strategy == 'mean':
                    fill_value = df[col].mean()
                else:
                    raise ValueError(f"Unknown strategy: {strategy}")
                
                df[col].fillna(fill_value, inplace=True)
                imputation_stats[col] = {
                    'missing_count': missing_count,
                    'fill_value': fill_value,
                    'strategy': strategy
                }
                
                if verbose:
                    print(f"  - {col}: {missing_count:,} values imputed with {strategy} = {fill_value:.2f}")
        
        return df
    
    @staticmethod
    def impute_categorical(df: pd.DataFrame,
                          columns: List[str] = None,
                          strategy: str = 'mode',
                          verbose: bool = True) -> pd.DataFrame:
        """
        Impute missing values in categorical columns
        
        Args:
            df: DataFrame to impute
            columns: List of columns to impute (None = all categorical with missing)
            strategy: Imputation strategy ('mode' or specific value)
            verbose: Whether to print imputation info
        
        Returns:
            pd.DataFrame: DataFrame with imputed values
        """
        df = df.copy()
        
        # Identify categorical columns with missing values
        if columns is None:
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns
            columns = [col for col in categorical_cols if df[col].isnull().any()]
        
        if not columns:
            if verbose:
                print("No categorical columns with missing values to impute")
            return df
        
        if verbose:
            print(f"\nImputing categorical columns using '{strategy}' strategy...")
        
        for col in columns:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                if strategy == 'mode':
                    fill_value = df[col].mode()[0]
                else:
                    fill_value = strategy
                
                df[col].fillna(fill_value, inplace=True)
                
                if verbose:
                    print(f"  - {col}: {missing_count:,} values imputed with {strategy} = {fill_value}")
        
        return df
    
    @staticmethod
    def impute_all(df: pd.DataFrame,
                   numerical_strategy: str = 'median',
                   categorical_strategy: str = 'mode',
                   verbose: bool = True) -> pd.DataFrame:
        """
        Impute all missing values in the dataset
        
        Args:
            df: DataFrame to impute
            numerical_strategy: Strategy for numerical columns
            categorical_strategy: Strategy for categorical columns
            verbose: Whether to print imputation info
        
        Returns:
            pd.DataFrame: DataFrame with all missing values imputed
        """
        if verbose:
            print("\n" + "="*70)
            print("MISSING VALUES IMPUTATION")
            print("="*70)
        
        # Analyze before imputation
        before_analysis = MissingValuesHandler.analyze_missing_values(df, verbose=False)
        
        if before_analysis['total_missing'] == 0:
            print("\n✓ No missing values to impute!")
            return df
        
        # Impute numerical columns
        df = MissingValuesHandler.impute_numerical(df, strategy=numerical_strategy, verbose=verbose)
        
        # Impute categorical columns
        df = MissingValuesHandler.impute_categorical(df, strategy=categorical_strategy, verbose=verbose)
        
        # Analyze after imputation
        after_analysis = MissingValuesHandler.analyze_missing_values(df, verbose=False)
        
        if verbose:
            print(f"\n{'Before Imputation:':<25} {before_analysis['total_missing']:,} missing values")
            print(f"{'After Imputation:':<25} {after_analysis['total_missing']:,} missing values")
            
            if after_analysis['total_missing'] == 0:
                print("\n✓ All missing values successfully imputed!")
            else:
                print(f"\n⚠ Warning: {after_analysis['total_missing']:,} missing values remaining")
        
        print("\n" + "="*70 + "\n")
        
        return df
    
    @staticmethod
    def save_imputation_report(df_before: pd.DataFrame,
                              df_after: pd.DataFrame,
                              output_path: str) -> None:
        """
        Save imputation report comparing before and after
        
        Args:
            df_before: DataFrame before imputation
            df_after: DataFrame after imputation
            output_path: Path to save the report
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        before_analysis = MissingValuesHandler.analyze_missing_values(df_before, verbose=False)
        after_analysis = MissingValuesHandler.analyze_missing_values(df_after, verbose=False)
        
        with open(output_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("MISSING VALUES IMPUTATION REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write("BEFORE IMPUTATION:\n")
            f.write("-"*70 + "\n")
            f.write(f"Total Missing Values: {before_analysis['total_missing']:,}\n")
            f.write(f"Rows with Missing: {before_analysis['rows_with_missing']:,}\n\n")
            
            if before_analysis['columns_with_missing']:
                f.write("Columns with Missing Values:\n")
                for col in before_analysis['columns_with_missing']:
                    f.write(f"  - {col}: {before_analysis['missing_by_column'][col]:,} "
                          f"({before_analysis['missing_percentage'][col]:.2f}%)\n")
            
            f.write("\n" + "="*70 + "\n\n")
            
            f.write("AFTER IMPUTATION:\n")
            f.write("-"*70 + "\n")
            f.write(f"Total Missing Values: {after_analysis['total_missing']:,}\n")
            f.write(f"Rows with Missing: {after_analysis['rows_with_missing']:,}\n\n")
            
            if after_analysis['columns_with_missing']:
                f.write("Columns with Remaining Missing Values:\n")
                for col in after_analysis['columns_with_missing']:
                    f.write(f"  - {col}: {after_analysis['missing_by_column'][col]:,} "
                          f"({after_analysis['missing_percentage'][col]:.2f}%)\n")
            else:
                f.write("✓ All missing values successfully imputed!\n")
            
            f.write("\n" + "="*70 + "\n")
        
        print(f"Imputation report saved to: {output_path}")


def main():
    """
    Test the missing values handler
    """
    print("Testing Missing Values Handler...")
    
    # Import data loader
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from preprocessing.data_loader import DataLoader
    
    # Load dataset
    df = DataLoader.load_dataset('data/CVD&HT_DataSet.csv', verbose=False)
    
    # Analyze missing values
    analysis = MissingValuesHandler.analyze_missing_values(df, verbose=True)
    
    # Make a copy for comparison
    df_before = df.copy()
    
    # Impute all missing values
    df_after = MissingValuesHandler.impute_all(df, verbose=True)
    
    # Save report
    MissingValuesHandler.save_imputation_report(
        df_before, 
        df_after, 
        'outputs/reports/missing_values_report.txt'
    )
    
    print("\n✓ Missing values handler test completed successfully!")


if __name__ == "__main__":
    main()