"""
Model 5: MLP Regressor (Optimized)
====================================

Neural Network using TensorFlow/Keras with specific architecture.
Configuration as per paper: 5 Hidden Nodes, 6,500 Epochs, ReLU activation.
Target: R² ~0.95
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
import json
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data_preprocessing import load_preprocessed_data

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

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

def plot_training_history(history, save_path):
    """Plot training history (loss curves)"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Plot training and validation loss
    ax.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Loss (MSE)', fontsize=12, fontweight='bold')
    ax.set_title('MLP Training History', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved plot: {save_path}")

def main():
    print("="*70)
    print("MODEL 5: MLP REGRESSOR (Optimized)")
    print("="*70)
    
    # Load preprocessed data
    print("\n[1/6] Loading preprocessed data...")
    X_train, X_test, y_train, y_test, feature_names = load_preprocessed_data()
    print(f"   ✓ Training samples: {len(X_train)}")
    print(f"   ✓ Testing samples: {len(X_test)}")
    print(f"   ✓ Features: {list(feature_names)}")
    
    # Standardize features (important for neural networks)
    print("\n[2/6] Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("   ✓ Features standardized (zero mean, unit variance)")
    
    # Build MLP model with specific architecture from paper
    print("\n[3/6] Building MLP architecture...")
    print("   Configuration (as per research paper):")
    print("     - Input layer: 5 features")
    print("     - Hidden layer: 5 nodes with ReLU activation")
    print("     - Output layer: 1 node (regression)")
    print("     - Optimizer: Adam")
    print("     - Loss: Mean Squared Error")
    print("     - Epochs: 6,500 (with early stopping)")
    
    model = Sequential([
        Dense(5, activation='relu', input_shape=(5,), name='hidden_layer'),
        Dense(1, name='output_layer')
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mse'])
    
    print("\n   Model Architecture:")
    model.summary()
    
    # Define callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=500,  # Stop if no improvement for 500 epochs
        restore_best_weights=True,
        verbose=1
    )
    
    # Train model
    print("\n[4/6] Training MLP model...")
    print("   Training with 6,500 epochs (early stopping enabled)...")
    print("   This may take a few minutes...\n")
    
    history = model.fit(
        X_train_scaled, y_train,
        epochs=6500,
        batch_size=32,
        validation_split=0.15,  # Use 15% of training data for validation
        callbacks=[early_stopping],
        verbose=0  # Suppress per-epoch output
    )
    
    final_epoch = len(history.history['loss'])
    print(f"\n   ✓ Training complete! Trained for {final_epoch} epochs")
    print(f"   ✓ Final training loss: {history.history['loss'][-1]:.4f}")
    print(f"   ✓ Final validation loss: {history.history['val_loss'][-1]:.4f}")
    
    # Make predictions
    print("\n[5/6] Making predictions...")
    y_train_pred = model.predict(X_train_scaled, verbose=0).flatten()
    y_test_pred = model.predict(X_test_scaled, verbose=0).flatten()
    print("   ✓ Predictions complete")
    
    # Calculate metrics
    print("\n[6/6] Calculating performance metrics...")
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
    
    # Check if target R² achieved
    if test_metrics['Testing_R2'] >= 0.90:
        print(f"\n   ✓ Excellent! Testing R² = {test_metrics['Testing_R2']:.4f}")
        print("   ✓ Model achieves high generalization performance")
    
    # Save results
    results = {
        'model_name': 'MLP (Optimized)',
        'model_type': 'Neural Network',
        'architecture': {
            'input_features': 5,
            'hidden_nodes': 5,
            'activation': 'ReLU',
            'max_epochs': 6500,
            'actual_epochs': final_epoch,
            'optimizer': 'Adam',
            'early_stopping_patience': 500
        },
        'metrics': all_metrics,
        'training_history': {
            'final_train_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1])
        }
    }
    
    with open('results_model_5_mlp_optimized.json', 'w') as f:
        json.dump(results, f, indent=4)
    print("\n   ✓ Results saved to: results_model_5_mlp_optimized.json")
    
    # Save model
    model_path = os.path.join('..', '..', 'models', 'model_5_mlp_optimized.keras')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"   ✓ Model saved to: {model_path}")
    
    # Generate visualizations
    print("\n[PLOTS] Generating visualizations...")
    os.makedirs('plots', exist_ok=True)
    
    plot_predictions(y_train, y_train_pred, 'Training', 'MLP (Optimized)', 
                    'plots/model_5_predictions_train.png')
    plot_predictions(y_test, y_test_pred, 'Testing', 'MLP (Optimized)', 
                    'plots/model_5_predictions_test.png')
    plot_residuals(y_train, y_train_pred, 'Training', 'MLP (Optimized)',
                  'plots/model_5_residuals_train.png')
    plot_residuals(y_test, y_test_pred, 'Testing', 'MLP (Optimized)',
                  'plots/model_5_residuals_test.png')
    plot_training_history(history, 'plots/model_5_training_history.png')
    
    print("\n" + "="*70)
    print("MODEL 5 COMPLETE: MLP (Optimized)")
    print("="*70 + "\n")
    
    return model, results, history

if __name__ == "__main__":
    model, results, history = main()
