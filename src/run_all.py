"""
Run All Models - Complete Pipeline Execution
=============================================

This script executes the entire ML pipeline:
1. Data preprocessing
2. All 5 model training and evaluation
3. Comprehensive comparison and reporting

Usage:
    python src/run_all.py
"""

import sys
import os
import time
from datetime import datetime

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def run_step(step_name, script_path):
    """Run a single step and track time"""
    print_header(f"STEP: {step_name}")
    start_time = time.time()
    
    try:
        # Execute the script
        with open(script_path, 'r') as f:
            exec(f.read(), {'__name__': '__main__', '__file__': script_path})
        
        elapsed = time.time() - start_time
        print(f"\n✓ {step_name} completed in {elapsed:.2f} seconds")
        return True
    except Exception as e:
        print(f"\n✗ {step_name} failed: {str(e)}")
        return False

def main():
    """Execute the complete pipeline"""
    print_header("LIQUEFACTION PREDICTION - COMPLETE PIPELINE")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    overall_start = time.time()
    
    # Define pipeline steps
    steps = [
        ("Data Preprocessing", "src/data_preprocessing.py"),
        ("Model 1: Linear Regression", "src/models/model_1_linear_regression.py"),
        ("Model 2: Random Forest", "src/models/model_2_random_forest.py"),
        ("Model 3: XGBoost (Default)", "src/models/model_3_xgboost_default.py"),
        ("Model 4: XGBoost (Tuned)", "src/models/model_4_xgboost_tuned.py"),
        ("Model 5: MLP (Optimized)", "src/models/model_5_mlp_optimized.py"),
        ("Model Comparison", "src/compare_all_models.py")
    ]
    
    # Track results
    results = []
    
    # Execute each step
    for step_name, script_path in steps:
        success = run_step(step_name, script_path)
        results.append((step_name, success))
        
        if not success:
            print(f"\n⚠ Warning: {step_name} failed. Continuing with next step...")
    
    # Print summary
    print_header("PIPELINE EXECUTION SUMMARY")
    
    print("Step Results:")
    for step_name, success in results:
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"  {status:<15} {step_name}")
    
    total_time = time.time() - overall_start
    successful = sum(1 for _, success in results if success)
    total = len(results)
    
    print(f"\nCompletion: {successful}/{total} steps successful")
    print(f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n" + "="*80)
    print("  OUTPUT LOCATIONS")
    print("="*80)
    print("  • Processed Data: data/preprocessed_data.npz")
    print("  • Model Results: results/*.json")
    print("  • Comparison Table: results/model_comparison_results.csv")
    print("  • Visualizations: plots/*.png")
    print("  • Saved Models: models/*.keras")
    print("="*80 + "\n")
    
    if successful == total:
        print("🎉 All steps completed successfully!")
        return 0
    else:
        print(f"⚠ {total - successful} step(s) failed. Check output above for details.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
