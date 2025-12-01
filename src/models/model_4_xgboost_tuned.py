"""
Model 4: XGBoost Regressor (Tuned)
====================================

Regularized XGBoost to combat overfitting.
Tuning: Reduced tree depth, lower learning rate, subsampling.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import json
import os
import pickle
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data_preprocessing import load_preprocessed_data

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def calculate_metrics(y_true, y_pred, dataset_name=""):
    """Calculate MSE, R², and RMSE"""
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mse)
    
    return {
        f'{dataset_name}_MSE': mse,
        f'{dataset_name}_R2': r2,
        f'{dataset_name}_RMSE': rmse
    }

def plot_predictions(y_true, y_pred, dataset_name, model_name, save_path):
    """Plot predicted vs actual values"""
    plt.figure(figsize=(10, 6))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    # Labels and title
    plt.xlabel('Actual Ncyc,L', fontsize=12, fontweight='bold')
    plt.ylabel('Predicted Ncyc,L', fontsize=12, fontweight='bold')
    plt.title(f'{model_name} - {dataset_name} Set\nPredicted vs Actual', 
              fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved plot: {save_path}")

def plot_residuals(y_true, y_pred, dataset_name, model_name, save_path):
    """Plot residuals"""
    residuals = y_true - y_pred
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Residual scatter plot
    ax1.scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
    ax1.axhline(y=0, color='r', linestyle='--', lw=2)
    ax1.set_xlabel('Predicted Ncyc,L', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Residuals', fontsize=11, fontweight='bold')
    ax1.set_title(f'Residual Plot - {dataset_name} Set', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Residual distribution
    ax2.hist(residuals, bins=20, edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Residuals', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax2.set_title(f'Residual Distribution - {dataset_name} Set', fontsize=12, fontweight='bold')
    ax2.axvline(x=0, color='r', linestyle='--', lw=2)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f'{model_name}', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved plot: {save_path}")

def plot_feature_importance(importances, feature_names, save_path):
    """Plot feature importance"""
    plt.figure(figsize=(10, 6))
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1]
    
    # Create bar plot
    plt.bar(range(len(importances)), importances[indices], alpha=0.8, edgecolor='black')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlabel('Features', fontsize=12, fontweight='bold')
    plt.ylabel('Importance', fontsize=12, fontweight='bold')
    plt.title('XGBoost (Tuned) - Feature Importance', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved plot: {save_path}")

def main():
    print("="*70)
    print("MODEL 4: XGBOOST REGRESSOR (Tuned)")
    print("="*70)
    
    # Load preprocessed data
    print("\n[1/5] Loading preprocessed data...")
    X_train, X_test, y_train, y_test, feature_names = load_preprocessed_data()
    print(f"   ✓ Training samples: {len(X_train)}")
    print(f"   ✓ Testing samples: {len(X_test)}")
    print(f"   ✓ Features: {list(feature_names)}")
    
    # Define tuned hyperparameters
    hyperparameters = {
        'max_depth': 3,              # Reduced tree depth to prevent overfitting
        'learning_rate': 0.05,        # Lower learning rate for gradual learning
        'n_estimators': 200,          # More trees with lower learning rate
        'subsample': 0.8,             # Subsample 80% of data per tree
        'colsample_bytree': 0.8,      # Use 80% of features per tree
        'random_state': 42,
        'n_jobs': -1
    }
    
    # Create and train model
    print("\n[2/5] Training XGBoost model (Tuned for regularization)...")
    print("   Configuration:")
    print(f"     - max_depth: {hyperparameters['max_depth']} (reduced to prevent overfitting)")
    print(f"     - learning_rate: {hyperparameters['learning_rate']} (lower for gradual learning)")
    print(f"     - n_estimators: {hyperparameters['n_estimators']}")
    print(f"     - subsample: {hyperparameters['subsample']} (row sampling)")
    print(f"     - colsample_bytree: {hyperparameters['colsample_bytree']} (feature sampling)")
    
    model = XGBRegressor(**hyperparameters)
    model.fit(X_train, y_train)
    print("   ✓ Model trained successfully")
    
    # Display feature importance
    print("\n   Feature Importance:")
    print(f"   {'Feature':<15} {'Importance':>15}")
    print("   " + "-"*30)
    for name, importance in zip(feature_names, model.feature_importances_):
        print(f"   {name:<15} {importance:>15.4f}")
    
    # Make predictions
    print("\n[3/5] Making predictions...")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    print("   ✓ Predictions complete")
    
    # Calculate metrics
    print("\n[4/5] Calculating performance metrics...")
    train_metrics = calculate_metrics(y_train, y_train_pred, "Training")
    test_metrics = calculate_metrics(y_test, y_test_pred, "Testing")
    
    all_metrics = {**train_metrics, **test_metrics}
    
    print("\n   " + "="*66)
    print(f"   {'PERFORMANCE METRICS':<30} {'Training':>15} {'Testing':>15}")
    print("   " + "="*66)
    print(f"   {'MSE (Mean Squared Error)':<30} {train_metrics['Training_MSE']:>15.4f} {test_metrics['Testing_MSE']:>15.4f}")
    print(f"   {'R² (Coefficient of Determination)':<30} {train_metrics['Training_R2']:>15.4f} {test_metrics['Testing_R2']:>15.4f}")
    print(f"   {'RMSE (Root Mean Squared Error)':<30} {train_metrics['Training_RMSE']:>15.4f} {test_metrics['Testing_RMSE']:>15.4f}")
    print("   " + "="*66)
    
    # Analyze generalization
    r2_gap = train_metrics['Training_R2'] - test_metrics['Testing_R2']
    print(f"\n   Generalization Analysis:")
    print(f"     - R² Gap (Train - Test): {r2_gap:.4f}")
    if r2_gap < 0.05:
        print("     ✓ Excellent generalization (minimal overfitting)")
    elif r2_gap < 0.1:
        print("     ✓ Good generalization")
    else:
        print("     ⚠ Some overfitting still present")
    
    # Save results
    results = {
        'model_name': 'XGBoost (Tuned)',
        'model_type': 'Gradient Boosting (Regularized)',
        'hyperparameters': hyperparameters,
        'metrics': all_metrics,
        'r2_gap': float(r2_gap),
        'feature_importance': {name: float(imp) for name, imp in zip(feature_names, model.feature_importances_)}
    }
    
    with open('results_model_4_xgboost_tuned.json', 'w') as f:
        json.dump(results, f, indent=4)
    print("\n   ✓ Results saved to: results_model_4_xgboost_tuned.json")
    
    # Save trained model
    model_path = os.path.join('..', 'models', 'model_4_xgboost_tuned.pkl')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"   ✓ Model saved to: {model_path}")
    
    # Generate visualizations
    print("\n[5/5] Generating visualizations...")
    os.makedirs('plots', exist_ok=True)
    
    plot_predictions(y_train, y_train_pred, 'Training', 'XGBoost (Tuned)', 
                    'plots/model_4_predictions_train.png')
    plot_predictions(y_test, y_test_pred, 'Testing', 'XGBoost (Tuned)', 
                    'plots/model_4_predictions_test.png')
    plot_residuals(y_train, y_train_pred, 'Training', 'XGBoost (Tuned)',
                  'plots/model_4_residuals_train.png')
    plot_residuals(y_test, y_test_pred, 'Testing', 'XGBoost (Tuned)',
                  'plots/model_4_residuals_test.png')
    plot_feature_importance(model.feature_importances_, feature_names,
                           'plots/model_4_feature_importance.png')
    
    print("\n" + "="*70)
    print("MODEL 4 COMPLETE: XGBoost (Tuned)")
    print("="*70 + "\n")
    
    return model, results

if __name__ == "__main__":
    model, results = main()
