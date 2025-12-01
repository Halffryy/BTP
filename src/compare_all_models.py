"""
Compare All Models
===================

Compile and compare results from all 5 ML models.
Generate comprehensive comparison tables and visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import pandas as pd
from data_preprocessing import load_preprocessed_data

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 7)

def load_all_results():
    """Load results from all model JSON files"""
    results = {}
    
    model_files = [
        ('Linear Regression', '../results/results_model_1_linear_regression.json'),
        ('Random Forest', '../results/results_model_2_random_forest.json'),
        ('XGBoost (Default)', '../results/results_model_3_xgboost_default.json'),
        ('XGBoost (Tuned)', '../results/results_model_4_xgboost_tuned.json'),
        ('MLP (Optimized)', '../results/results_model_5_mlp_optimized.json')
    ]
    
    for model_name, filename in model_files:
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                results[model_name] = json.load(f)
        else:
            print(f"⚠ Warning: {filename} not found. Run the corresponding model script first.")
    
    return results

def create_comparison_table(results):
    """Create a comparison table matching the paper's format"""
    
    # Prepare data for table
    data = []
    for model_name, result in results.items():
        metrics = result['metrics']
        data.append({
            'Model': model_name,
            'Training MSE': metrics.get('Training_MSE', 0),
            'Training R²': metrics.get('Training_R2', 0),
            'Training RMSE': metrics.get('Training_RMSE', 0),
            'Testing MSE': metrics.get('Testing_MSE', 0),
            'Testing R²': metrics.get('Testing_R2', 0),
            'Testing RMSE': metrics.get('Testing_RMSE', 0)
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    return df

def plot_r2_comparison(df, save_path):
    """Plot R² comparison for all models"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(df))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, df['Training R²'], width, label='Training R²', 
                   alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, df['Testing R²'], width, label='Testing R²', 
                   alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax.set_title('R² Comparison Across All Models', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df['Model'], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.05])
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {save_path}")

def plot_rmse_comparison(df, save_path):
    """Plot RMSE comparison for all models"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(df))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, df['Training RMSE'], width, label='Training RMSE', 
                   alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, df['Testing RMSE'], width, label='Testing RMSE', 
                   alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('RMSE', fontsize=12, fontweight='bold')
    ax.set_title('RMSE Comparison Across All Models', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df['Model'], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {save_path}")

def plot_all_predictions_combined(save_path):
    """Create a combined plot showing predictions from all models"""
    # Load data
    X_train, X_test, y_train, y_test, feature_names = load_preprocessed_data()
    
    # Load all model results to get predictions
    # For simplicity, we'll show just test set performance
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    model_info = [
        ('Linear Regression', 'plots/model_1_predictions_test.png'),
        ('Random Forest', 'plots/model_2_predictions_test.png'),
        ('XGBoost (Default)', 'plots/model_3_predictions_test.png'),
        ('XGBoost (Tuned)', 'plots/model_4_predictions_test.png'),
        ('MLP (Optimized)', 'plots/model_5_predictions_test.png')
    ]
    
    # This is a placeholder - in production, we'd load actual predictions
    # For now, we reference that individual plots exist
    
    plt.suptitle('Model Predictions Comparison\n(See individual model plots for details)', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {save_path}")

def plot_overfitting_analysis(df, save_path):
    """Analyze overfitting by plotting R² gap"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Calculate R² gap (overfitting indicator)
    r2_gap = df['Training R²'] - df['Testing R²']
    
    colors = ['green' if gap < 0.05 else 'orange' if gap < 0.1 else 'red' for gap in r2_gap]
    
    bars = ax.bar(df['Model'], r2_gap, alpha=0.8, edgecolor='black', color=colors)
    
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('R² Gap (Training - Testing)', fontsize=12, fontweight='bold')
    ax.set_title('Overfitting Analysis\n(Lower gap = Better generalization)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticklabels(df['Model'], rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0.05, color='green', linestyle='--', alpha=0.5, label='Good (<0.05)')
    ax.axhline(y=0.1, color='orange', linestyle='--', alpha=0.5, label='Acceptable (<0.10)')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}',
               ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {save_path}")

def main():
    print("="*70)
    print("COMPARING ALL MODELS")
    print("="*70)
    
    # Load all results
    print("\n[1/4] Loading results from all models...")
    results = load_all_results()
    print(f"   ✓ Loaded {len(results)} model results")
    
    # Create comparison table
    print("\n[2/4] Creating comparison table...")
    df = create_comparison_table(results)
    
    # Display table
    print("\n" + "="*120)
    print("PERFORMANCE COMPARISON TABLE")
    print("="*120)
    print(df.to_string(index=False))
    print("="*120)
    
    # Save table to CSV
    csv_path = os.path.join('..', 'results', 'model_comparison_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\n   ✓ Comparison table saved to: {csv_path}")
    
    # Find best models
    print("\n[3/4] Identifying best models...")
    best_train_r2 = df.loc[df['Training R²'].idxmax()]
    best_test_r2 = df.loc[df['Testing R²'].idxmax()]
    best_test_rmse = df.loc[df['Testing RMSE'].idxmin()]
    
    print(f"\n   Best Training R²: {best_train_r2['Model']} ({best_train_r2['Training R²']:.4f})")
    print(f"   Best Testing R²: {best_test_r2['Model']} ({best_test_r2['Testing R²']:.4f})")
    print(f"   Best Testing RMSE: {best_test_rmse['Model']} ({best_test_rmse['Testing RMSE']:.4f})")
    
    # Generate comparison visualizations
    print("\n[4/4] Generating comparison visualizations...")
    os.makedirs('plots', exist_ok=True)
    
    plot_r2_comparison(df, 'plots/comparison_r2_scores.png')
    plot_rmse_comparison(df, 'plots/comparison_rmse.png')
    plot_overfitting_analysis(df, 'plots/comparison_overfitting_analysis.png')
    
    # Save comprehensive summary
    summary = {
        'comparison_table': df.to_dict('records'),
        'best_models': {
            'best_training_r2': best_train_r2['Model'],
            'best_testing_r2': best_test_r2['Model'],
            'best_testing_rmse': best_test_rmse['Model']
        },
        'all_model_details': results
    }
    
    json_path = os.path.join('..', 'results', 'comprehensive_comparison.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"   ✓ Comprehensive summary saved to: {json_path}")
    
    print("\n" + "="*70)
    print("COMPARISON COMPLETE")
    print("="*70)
    print("\nKey Findings:")
    print(f"  • Best overall model (Testing R²): {best_test_r2['Model']}")
    print(f"  • All results saved in 'plots/' directory")
    print(f"  • Detailed comparison in 'model_comparison_results.csv'")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
