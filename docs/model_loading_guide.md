# Model Loading Guide

This guide shows you how to load and use the saved models for making predictions.

## Saved Models

All 5 trained models are saved in the `models/` directory:

1. `model_1_linear_regression.pkl` - Linear Regression (Baseline)
2. `model_2_random_forest.pkl` - Random Forest Regressor  
3. `model_3_xgboost_default.pkl` - XGBoost (Default)
4. `model_4_xgboost_tuned.pkl` - XGBoost (Tuned)
5. `model_5_mlp_optimized.keras` - MLP Neural Network 🏆

## Loading Models

### Models 1-4 (Pickle format)

```python
import pickle
import numpy as np

# Load any sklearn/xgboost model
with open('models/model_1_linear_regression.pkl', 'rb') as f:
    model = pickle.load(f)

# Make predictions
X_new = np.array([[1.5, 0.25, 1.2, 1.0, 35.5]])  # Example features
prediction = model.predict(X_new)
print(f"Predicted Ncyc,L: {prediction[0]:.2f}")
```

### Model 5 (Keras format)

```python
from tensorflow import keras
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load MLP model
model = keras.models.load_model('models/model_5_mlp_optimized.keras')

# IMPORTANT: MLP requires standardized inputs
# You need to use the same scaler that was used during training
# Or create one trained on the original training data

X_new = np.array([[1.5, 0.25, 1.2, 1.0, 35.5]])
# scaler = ... (load or recreate from training data)
# X_new_scaled = scaler.transform(X_new)
# prediction = model.predict(X_new_scaled)
```

## Complete Example with Data Preprocessing

```python
import pickle
from tensorflow import keras
import sys
import os

# Add src to path
sys.path.insert(0, 'src')
from data_preprocessing import load_preprocessed_data

# Load preprocessed data (includes train/test splits)
X_train, X_test, y_train, y_test, feature_names = load_preprocessed_data()

print("Feature names:", feature_names)
print("Test set shape:", X_test.shape)

# Example 1: Load and use Linear Regression
with open('models/model_1_linear_regression.pkl', 'rb') as f:
    lr_model = pickle.load(f)

lr_predictions = lr_model.predict(X_test[:5])
print("\\nLinear Regression predictions (first 5):")
for i, (pred, actual) in enumerate(zip(lr_predictions, y_test[:5])):
    print(f"  Sample {i+1}: Predicted={pred:.2f}, Actual={actual:.2f}")

# Example 2: Load and use Random Forest
with open('models/model_2_random_forest.pkl', 'rb') as f:
    rf_model = pickle.load(f)

rf_predictions = rf_model.predict(X_test[:5])
print("\\nRandom Forest predictions (first 5):")
for i, (pred, actual) in enumerate(zip(rf_predictions, y_test[:5])):
    print(f"  Sample {i+1}: Predicted={pred:.2f}, Actual={actual:.2f}")

# Example 3: Load and use Best Model (MLP)
from sklearn.preprocessing import StandardScaler

mlp_model = keras.models.load_model('models/model_5_mlp_optimized.keras')

# Standardize features (MLP requires this)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mlp_predictions = mlp_model.predict(X_test_scaled[:5], verbose=0).flatten()
print("\\nMLP Optimized predictions (first 5):")
for i, (pred, actual) in enumerate(zip(mlp_predictions, y_test[:5])):
    print(f"  Sample {i+1}: Predicted={pred:.2f}, Actual={actual:.2f}")
```

## Making New Predictions

For completely new data points:

```python
import pickle
import numpy as np

# Load the best model (MLP) or any other model
with open('models/model_2_random_forest.pkl', 'rb') as f:
    model = pickle.load(f)

# Create new sample data
# Features: X1:(1+t/H), X2:CSR, X3:(1+z/H), X4:(1+n/N), X5:Dr,m
new_samples = np.array([
    [1.0, 0.20, 1.0, 1.0, 30.0],  # Sample 1
    [1.5, 0.30, 1.5, 1.2, 40.0],  # Sample 2
    [2.0, 0.25, 1.8, 1.5, 35.0],  # Sample 3
])

predictions = model.predict(new_samples)

print("Predictions for new samples:")
for i, pred in enumerate(predictions, 1):
    print(f"  Sample {i}: {pred:.2f} cycles to liquefaction")
```

## Model Comparison

Use all 5 models to get ensemble predictions:

```python
import pickle
import numpy as np
from tensorflow import keras
from sklearn.preprocessing import StandardScaler

# Sample data
X_new = np.array([[1.5, 0.25, 1.2, 1.0, 35.5]])

# Load all models
models = {}
for i in range(1, 5):
    with open(f'models/model_{i}_*.pkl', 'rb') as f:
        models[f'model_{i}'] = pickle.load(f)

# Get predictions from all models
predictions = {}
for name, model in models.items():
    predictions[name] = model.predict(X_new)[0]

print("Predictions from all models:")
for name, pred in predictions.items():
    print(f"  {name}: {pred:.2f}")

# Ensemble average (simple average of all predictions)
ensemble_pred = np.mean(list(predictions.values()))
print(f"\\nEnsemble prediction (average): {ensemble_pred:.2f}")
```

## Best Practices

1. **Use the Best Model**: MLP (model_5) achieved the highest testing R² (0.647)
2. **Standardization**: Always standardize inputs for MLP (neural network)
3. **No Standardization Needed**: For Linear Regression, Random Forest, XGBoost
4. **Feature Order**: Maintain order: X1, X2, X3, X4, X5
5. **Feature Ranges**: Ensure new data is within reasonable ranges of training data

## Feature Definitions Reminder

- **X1**: (1+t/H) - Thickness ratio
- **X2**: CSR - Cyclic Stress Ratio
- **X3**: (1+z/H) - Depth ratio
- **X4**: (1+n/N) - Layer ratio
- **X5**: Dr,m - Overall relative density (%)

**Target**: Ncyc,L - Number of cycles to liquefaction
