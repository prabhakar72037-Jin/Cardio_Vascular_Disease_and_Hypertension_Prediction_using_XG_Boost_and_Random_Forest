"""
Threshold Optimization Utility

Finds optimal prediction threshold to maximize F1-score for imbalanced datasets.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from typing import Dict, Any


class ThresholdOptimizer:
    """
    Optimizes classification threshold for better F1-score
    """
    
    @staticmethod
    def find_optimal_threshold(y_true: np.ndarray, 
                              y_proba: np.ndarray,
                              metric: str = 'f1',
                              threshold_range: tuple = (0.2, 0.8),
                              step: float = 0.01,
                              verbose: bool = True) -> Dict[str, Any]:
        """
        Find optimal threshold for classification
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities (for positive class)
            metric: Metric to optimize ('f1', 'precision', 'recall')
            threshold_range: Range to search (min, max)
            step: Step size for threshold search
            verbose: Whether to print results
        
        Returns:
            dict: Optimal threshold and metrics
        """
        thresholds = np.arange(threshold_range[0], threshold_range[1], step)
        
        best_threshold = 0.5
        best_score = 0
        results = []
        
        metric_func = {
            'f1': f1_score,
            'precision': precision_score,
            'recall': recall_score
        }[metric]
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            
            score = metric_func(y_true, y_pred)
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            
            results.append({
                'threshold': threshold,
                'score': score,
                'accuracy': acc,
                'f1_score': f1
            })
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        # Get metrics at optimal threshold
        y_pred_optimal = (y_proba >= best_threshold).astype(int)
        
        optimal_metrics = {
            'optimal_threshold': best_threshold,
            'accuracy': accuracy_score(y_true, y_pred_optimal),
            'f1_score': f1_score(y_true, y_pred_optimal),
            'precision': precision_score(y_true, y_pred_optimal),
            'recall': recall_score(y_true, y_pred_optimal),
            'optimized_metric': metric,
            'optimized_score': best_score
        }
        
        # Compare with default threshold (0.5)
        y_pred_default = (y_proba >= 0.5).astype(int)
        default_metrics = {
            'threshold': 0.5,
            'accuracy': accuracy_score(y_true, y_pred_default),
            'f1_score': f1_score(y_true, y_pred_default),
            'precision': precision_score(y_true, y_pred_default),
            'recall': recall_score(y_true, y_pred_default),
        }
        
        if verbose:
            print("\n" + "="*70)
            print(f"THRESHOLD OPTIMIZATION (Optimizing {metric.upper()})")
            print("="*70)
            
            print(f"\nDefault Threshold (0.5):")
            print(f"  - Accuracy:  {default_metrics['accuracy']:.4f}")
            print(f"  - F1-Score:  {default_metrics['f1_score']:.4f}")
            print(f"  - Precision: {default_metrics['precision']:.4f}")
            print(f"  - Recall:    {default_metrics['recall']:.4f}")
            
            print(f"\nOptimal Threshold ({best_threshold:.2f}):")
            print(f"  - Accuracy:  {optimal_metrics['accuracy']:.4f}")
            print(f"  - F1-Score:  {optimal_metrics['f1_score']:.4f}")
            print(f"  - Precision: {optimal_metrics['precision']:.4f}")
            print(f"  - Recall:    {optimal_metrics['recall']:.4f}")
            
            print(f"\nImprovement:")
            print(f"  - Accuracy:  {optimal_metrics['accuracy'] - default_metrics['accuracy']:+.4f}")
            print(f"  - F1-Score:  {optimal_metrics['f1_score'] - default_metrics['f1_score']:+.4f}")
            print(f"  - Precision: {optimal_metrics['precision'] - default_metrics['precision']:+.4f}")
            print(f"  - Recall:    {optimal_metrics['recall'] - default_metrics['recall']:+.4f}")
            print("="*70 + "\n")
        
        return {
            'optimal': optimal_metrics,
            'default': default_metrics,
            'all_thresholds': results
        }
    
    @staticmethod
    def apply_optimal_threshold(y_proba: np.ndarray, threshold: float) -> np.ndarray:
        """
        Apply custom threshold to probabilities
        
        Args:
            y_proba: Predicted probabilities
            threshold: Custom threshold
        
        Returns:
            np.ndarray: Binary predictions
        """
        return (y_proba >= threshold).astype(int)


def main():
    """
    Test threshold optimizer
    """
    # Create synthetic imbalanced data for testing
    np.random.seed(42)
    
    # Simulate imbalanced test set (65% class 0, 35% class 1)
    n_samples = 1000
    y_true = np.random.choice([0, 1], size=n_samples, p=[0.65, 0.35])
    
    # Simulate probabilities (slightly biased toward class 0)
    y_proba = np.random.beta(2, 5, size=n_samples)
    y_proba[y_true == 1] = np.random.beta(5, 2, size=(y_true == 1).sum())
    
    # Find optimal threshold
    optimizer = ThresholdOptimizer()
    results = optimizer.find_optimal_threshold(y_true, y_proba, metric='f1', verbose=True)
    
    print("\n✓ Threshold optimization test completed!")
    print(f"✓ Optimal threshold found: {results['optimal']['optimal_threshold']:.2f}")
    print(f"✓ F1-score improvement: {results['optimal']['f1_score'] - results['default']['f1_score']:+.4f}")


if __name__ == "__main__":
    main()