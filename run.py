#!/usr/bin/env python
"""
Convenience script to run different components of the CVD & HT Prediction System
"""

import os
import sys
import argparse


def run_training():
    """Run complete training pipeline"""
    print("\n🚀 Starting model training pipeline...")
    os.system("python train_all_models.py")


def run_shap_analysis():
    """Run SHAP analysis"""
    print("\n🔍 Starting SHAP analysis...")
    os.system("python src/explainability/shap_analyzer.py")


def run_flask_api():
    """Run Flask API server"""
    print("\n🌐 Starting Flask API server...")
    os.system("python src/api/flask_app.py")


def run_streamlit_ui():
    """Run Streamlit UI"""
    print("\n🎨 Starting Streamlit UI...")
    os.system("streamlit run src/ui/streamlit_app.py")


def run_all():
    """Run training and analysis, then start UI"""
    print("\n🎯 Running complete pipeline...")
    run_training()
    run_shap_analysis()
    print("\n✅ Training and analysis complete!")
    print("\nYou can now run:")
    print("  - Flask API: python run.py --api")
    print("  - Streamlit UI: python run.py --ui")


def main():
    parser = argparse.ArgumentParser(
        description="CVD & HT Prediction System - Run Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --train          # Train all models
  python run.py --shap           # Generate SHAP analysis
  python run.py --api            # Start Flask API
  python run.py --ui             # Start Streamlit UI
  python run.py --all            # Train + SHAP analysis
        """
    )
    
    parser.add_argument('--train', action='store_true',
                       help='Run complete training pipeline')
    parser.add_argument('--shap', action='store_true',
                       help='Generate SHAP analysis for all models')
    parser.add_argument('--api', action='store_true',
                       help='Start Flask API server')
    parser.add_argument('--ui', action='store_true',
                       help='Start Streamlit UI')
    parser.add_argument('--all', action='store_true',
                       help='Run training and SHAP analysis')
    
    args = parser.parse_args()
    
    # If no arguments, show help
    if not any(vars(args).values()):
        parser.print_help()
        return
    
    # Execute based on arguments
    if args.all:
        run_all()
    elif args.train:
        run_training()
    elif args.shap:
        run_shap_analysis()
    elif args.api:
        run_flask_api()
    elif args.ui:
        run_streamlit_ui()


if __name__ == "__main__":
    main()