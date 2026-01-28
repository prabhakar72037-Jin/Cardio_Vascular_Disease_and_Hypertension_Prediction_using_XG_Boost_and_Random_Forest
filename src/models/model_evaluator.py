"""
Model Evaluator Module

Evaluates and compares all trained models, identifies best performers.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                            classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
import json
import shutil
import os
import sys
from typing import Dict, Any, List, Tuple
import warnings

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ModelEvaluator:
    """
    Evaluates and compares multiple models
    """
    
    def __init__(self):
        """Initialize model evaluator"""
        self.evaluation_results = {}
        self.best_models = {}
    
    def evaluate_model(self, 
                      model: Any,
                      X_test: pd.DataFrame,
                      y_test: pd.Series,
                      model_name: str,
                      prediction_type: str) -> Dict[str, Any]:
        """
        Evaluate a single model
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            prediction_type: 'cvd' or 'ht'
        
        Returns:
            dict: Evaluation metrics
        """
        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        results = {
            'model_name': model_name,
            'prediction_type': prediction_type,
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba),
            'weighted_score': 0.0,  # Will be calculated
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        # Calculate weighted score: 0.4*Accuracy + 0.3*F1 + 0.3*ROC_AUC
        results['weighted_score'] = (
            0.4 * results['accuracy'] + 
            0.3 * results['f1_score'] + 
            0.3 * results['roc_auc']
        )
        
        return results
    
    def compare_models(self,
                      models: Dict[str, Any],
                      X_test_dict: Dict[str, pd.DataFrame],
                      y_test_dict: Dict[str, pd.Series],
                      verbose: bool = True) -> Dict[str, Any]:
        """
        Compare multiple models
        
        Args:
            models: Dictionary of models {name: model}
            X_test_dict: Dictionary of test features {name: X_test}
            y_test_dict: Dictionary of test labels {name: y_test}
            verbose: Whether to print comparison
        
        Returns:
            dict: Comparison results
        """
        if verbose:
            print("\n" + "="*80)
            print("MODEL EVALUATION AND COMPARISON")
            print("="*80)
        
        self.evaluation_results = {}
        
        for model_key, model in models.items():
            # Determine prediction type from model key
            if 'cvd' in model_key.lower():
                pred_type = 'cvd'
                X_test = X_test_dict['cvd']
                y_test = y_test_dict['cvd']
            else:
                pred_type = 'ht'
                X_test = X_test_dict['ht']
                y_test = y_test_dict['ht']
            
            # Evaluate model
            results = self.evaluate_model(model, X_test, y_test, model_key, pred_type)
            self.evaluation_results[model_key] = results
            
            if verbose:
                print(f"\n{model_key.upper()}:")
                print(f"  - Accuracy:  {results['accuracy']:.4f}")
                print(f"  - F1-Score:  {results['f1_score']:.4f}")
                print(f"  - ROC-AUC:   {results['roc_auc']:.4f}")
                print(f"  - Weighted:  {results['weighted_score']:.4f}")
        
        # Identify best models
        self.identify_best_models(verbose=verbose)
        
        if verbose:
            print("\n" + "="*80 + "\n")
        
        return self.evaluation_results
    
    def identify_best_models(self, verbose: bool = True) -> Dict[str, str]:
        """
        Identify best models for each prediction type
        
        Args:
            verbose: Whether to print best models
        
        Returns:
            dict: Best model names for each prediction type
        """
        # Separate models by prediction type
        cvd_models = {k: v for k, v in self.evaluation_results.items() 
                     if v['prediction_type'] == 'cvd'}
        ht_models = {k: v for k, v in self.evaluation_results.items() 
                    if v['prediction_type'] == 'ht'}
        
        # Find best CVD model
        best_cvd = max(cvd_models.items(), key=lambda x: x[1]['weighted_score'])
        self.best_models['cvd'] = {
            'model_name': best_cvd[0],
            'metrics': best_cvd[1]
        }
        
        # Find best HT model
        best_ht = max(ht_models.items(), key=lambda x: x[1]['weighted_score'])
        self.best_models['ht'] = {
            'model_name': best_ht[0],
            'metrics': best_ht[1]
        }
        
        if verbose:
            print("\n" + "="*80)
            print("BEST MODELS IDENTIFIED")
            print("="*80)
            
            print(f"\nBest CVD Model: {self.best_models['cvd']['model_name'].upper()}")
            print(f"  - Accuracy:  {self.best_models['cvd']['metrics']['accuracy']:.4f}")
            print(f"  - F1-Score:  {self.best_models['cvd']['metrics']['f1_score']:.4f}")
            print(f"  - ROC-AUC:   {self.best_models['cvd']['metrics']['roc_auc']:.4f}")
            print(f"  - Weighted:  {self.best_models['cvd']['metrics']['weighted_score']:.4f}")
            
            print(f"\nBest HT Model: {self.best_models['ht']['model_name'].upper()}")
            print(f"  - Accuracy:  {self.best_models['ht']['metrics']['accuracy']:.4f}")
            print(f"  - F1-Score:  {self.best_models['ht']['metrics']['f1_score']:.4f}")
            print(f"  - ROC-AUC:   {self.best_models['ht']['metrics']['roc_auc']:.4f}")
            print(f"  - Weighted:  {self.best_models['ht']['metrics']['weighted_score']:.4f}")
        
        return {
            'best_cvd': self.best_models['cvd']['model_name'],
            'best_ht': self.best_models['ht']['model_name']
        }
    
    def save_comparison_report(self, output_path: str) -> None:
        """
        Save model comparison report to JSON
        
        Args:
            output_path: Path to save the report
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        report = {
            'evaluation_results': self.evaluation_results,
            'best_models': self.best_models
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nModel comparison report saved to: {output_path}")
    
    def copy_best_models(self, 
                        source_dir: str = 'models',
                        dest_dir: str = 'best_models',
                        verbose: bool = True) -> None:
        """
        Copy best models to best_models directory
        
        Args:
            source_dir: Directory containing all models
            dest_dir: Directory to copy best models to
            verbose: Whether to print copy info
        """
        os.makedirs(dest_dir, exist_ok=True)
        
        if verbose:
            print("\n" + "="*80)
            print("COPYING BEST MODELS")
            print("="*80)
        
        for pred_type, model_info in self.best_models.items():
            model_name = model_info['model_name']
            
            # Construct source and destination paths
            source_path = os.path.join(source_dir, f"{model_name}.pkl")
            dest_path = os.path.join(dest_dir, f"best_{pred_type}_model.pkl")
            
            # Copy the model
            if os.path.exists(source_path):
                shutil.copy2(source_path, dest_path)
                if verbose:
                    print(f"\n✓ Copied {model_name}.pkl")
                    print(f"  → {dest_path}")
            else:
                print(f"\n✗ Warning: Source model not found: {source_path}")
        
        if verbose:
            print("\n" + "="*80 + "\n")
    
    def visualize_comparison(self, save_path: str = None) -> None:
        """
        Create visualization comparing all models
        
        Args:
            save_path: Path to save the figure
        """
        if not self.evaluation_results:
            print("No evaluation results to visualize")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Prepare data
        model_names = list(self.evaluation_results.keys())
        metrics = ['accuracy', 'f1_score', 'roc_auc', 'weighted_score']
        metric_labels = ['Accuracy', 'F1-Score', 'ROC-AUC', 'Weighted Score']
        
        # Separate CVD and HT models
        cvd_models = [k for k in model_names if 'cvd' in k.lower()]
        ht_models = [k for k in model_names if 'ht' in k.lower()]
        
        # Plot 1: CVD Models Comparison
        ax1 = axes[0, 0]
        x = np.arange(len(metrics))
        width = 0.35
        
        cvd_scores = [[self.evaluation_results[m][metric] for metric in metrics] 
                     for m in cvd_models]
        
        for i, (model, scores) in enumerate(zip(cvd_models, cvd_scores)):
            offset = width * (i - len(cvd_models)/2 + 0.5)
            ax1.bar(x + offset, scores, width, label=model, alpha=0.8)
        
        ax1.set_xlabel('Metrics', fontweight='bold')
        ax1.set_ylabel('Score', fontweight='bold')
        ax1.set_title('CVD Models Comparison', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(metric_labels)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim([0, 1])
        
        # Plot 2: HT Models Comparison
        ax2 = axes[0, 1]
        
        ht_scores = [[self.evaluation_results[m][metric] for metric in metrics] 
                    for m in ht_models]
        
        for i, (model, scores) in enumerate(zip(ht_models, ht_scores)):
            offset = width * (i - len(ht_models)/2 + 0.5)
            ax2.bar(x + offset, scores, width, label=model, alpha=0.8)
        
        ax2.set_xlabel('Metrics', fontweight='bold')
        ax2.set_ylabel('Score', fontweight='bold')
        ax2.set_title('HT Models Comparison', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(metric_labels)
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_ylim([0, 1])
        
        # Plot 3: Confusion Matrix - Best CVD Model
        ax3 = axes[1, 0]
        best_cvd_name = self.best_models['cvd']['model_name']
        cm_cvd = np.array(self.evaluation_results[best_cvd_name]['confusion_matrix'])
        
        sns.heatmap(cm_cvd, annot=True, fmt='d', cmap='Blues', ax=ax3,
                   xticklabels=['No CVD', 'CVD'], 
                   yticklabels=['No CVD', 'CVD'])
        ax3.set_xlabel('Predicted', fontweight='bold')
        ax3.set_ylabel('Actual', fontweight='bold')
        ax3.set_title(f'Confusion Matrix - {best_cvd_name.upper()}', 
                     fontsize=14, fontweight='bold')
        
        # Plot 4: Confusion Matrix - Best HT Model
        ax4 = axes[1, 1]
        best_ht_name = self.best_models['ht']['model_name']
        cm_ht = np.array(self.evaluation_results[best_ht_name]['confusion_matrix'])
        
        sns.heatmap(cm_ht, annot=True, fmt='d', cmap='Greens', ax=ax4,
                   xticklabels=['No HT', 'HT'],
                   yticklabels=['No HT', 'HT'])
        ax4.set_xlabel('Predicted', fontweight='bold')
        ax4.set_ylabel('Actual', fontweight='bold')
        ax4.set_title(f'Confusion Matrix - {best_ht_name.upper()}', 
                     fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nModel comparison visualization saved to: {save_path}")
            plt.close()
        else:
            plt.show()


def main():
    """
    Test model evaluator
    """
    print("Model evaluator test will be run as part of the complete training pipeline")


if __name__ == "__main__":
    main()