"""
Data Preprocessing Module for Liquefaction Potential Prediction
================================================================

This module loads and preprocesses the Mega Database for AI.xlsx file,
extracting the required features and target variable for ML model training.

Features:
- X1: (1+t/H) - Thickness ratio
- X2: CSR - Cyclic Stress Ratio  
- X3: (1+z/H) - Depth ratio
- X4: (1+n/N) - Layer ratio
- X5: Dr,m - Overall Density

Target:
- Y: Ncyc,L - Number of cycles to liquefaction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

def load_and_preprocess_data(filepath='../data/Mega Database for AI.xlsx', test_size=0.2, random_state=42):
    """
    Load and preprocess the liquefaction database.
    
    Parameters:
    -----------
    filepath : str
        Path to the Excel file
    test_size : float
        Proportion of data for testing (default: 0.2)
    random_state : int
        Random seed for reproducibility (default: 42)
        
    Returns:
    --------
    X_train, X_test, y_train, y_test : numpy arrays
        Training and testing data splits
    feature_names : list
        Names of the features
    """
    
    print("="*70)
    print("Data Preprocessing for Liquefaction Potential Prediction")
    print("="*70)
    
    # Load Excel file without header first
    print(f"\n[1/6] Loading data from {filepath}...")
    df_raw = pd.read_excel(filepath, header=None)
    print(f"   ✓ Raw data shape: {df_raw.shape}")
    
    # Extract headers from row 2 (index 2)
    print("\n[2/6] Extracting headers from row 3 (index 2)...")
    headers = df_raw.iloc[2].values
    print(f"   ✓ Headers extracted: {len(headers)} columns")
    
    # Extract data starting from row 3 (index 3)
    print("\n[3/6] Extracting data rows (starting from index 3)...")
    df_data = df_raw.iloc[3:].copy()
    df_data.columns = range(len(df_data.columns))  # Reset column indices
    
    # Map the required columns based on the structure
    # Target: Ncyc,L (column 16)
    # X1: (1+t/H) (column 17)
    # X2: CSR (column 18)
    # X3: (1+z/H) (column 19)
    # X4: (1+n/N) (column 20)
    # X5: Dr,m (column 13)
    
    print("\n[4/6] Mapping features and target variable...")
    feature_columns = [17, 18, 19, 20, 13]  # X1, X2, X3, X4, X5
    target_column = 16  # Ncyc,L
    
    feature_names = ['X1:(1+t/H)', 'X2:CSR', 'X3:(1+z/H)', 'X4:(1+n/N)', 'X5:Dr,m']
    
    # Extract features and target
    X = df_data[feature_columns].copy()
    y = df_data[target_column].copy()
    
    # Assign feature names
    X.columns = feature_names
    
    print(f"   ✓ Features extracted: {feature_names}")
    print(f"   ✓ Target extracted: Ncyc,L")
    print(f"   ✓ Initial dataset shape: {X.shape}")
    
    # Clean data: Force numeric conversion and remove nulls
    print("\n[5/6] Cleaning data (forcing numeric conversion, removing nulls)...")
    
    # Convert to numeric, coercing errors to NaN
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    y = pd.to_numeric(y, errors='coerce')
    
    # Combine for easier null removal
    data_combined = pd.concat([X, y.rename('Ncyc,L')], axis=1)
    
    # Remove rows with any null values
    initial_rows = len(data_combined)
    data_combined = data_combined.dropna()
    final_rows = len(data_combined)
    
    print(f"   ✓ Rows before cleaning: {initial_rows}")
    print(f"   ✓ Rows after cleaning: {final_rows}")
    print(f"   ✓ Rows removed: {initial_rows - final_rows}")
    
    # Separate back into X and y
    X = data_combined[feature_names].values
    y = data_combined['Ncyc,L'].values
    
    # Display data statistics
    print("\n   Data Statistics:")
    print(f"   {'Feature':<15} {'Min':>10} {'Max':>10} {'Mean':>10} {'Std':>10}")
    print("   " + "-"*60)
    for i, name in enumerate(feature_names):
        print(f"   {name:<15} {X[:, i].min():>10.2f} {X[:, i].max():>10.2f} {X[:, i].mean():>10.2f} {X[:, i].std():>10.2f}")
    print(f"   {'Ncyc,L':<15} {y.min():>10.2f} {y.max():>10.2f} {y.mean():>10.2f} {y.std():>10.2f}")
    
    # Split into training and testing sets
    print(f"\n[6/6] Splitting data (Train: {int((1-test_size)*100)}%, Test: {int(test_size*100)}%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"   ✓ Training set: {X_train.shape[0]} samples")
    print(f"   ✓ Testing set: {X_test.shape[0]} samples")
    
    # Save preprocessed data
    print("\n[SAVE] Saving preprocessed data...")
    save_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'preprocessed_data.npz')
    np.savez(save_path, 
             X_train=X_train, X_test=X_test, 
             y_train=y_train, y_test=y_test,
             feature_names=feature_names)
    print(f"   ✓ Saved to: {save_path}")
    
    print("\n" + "="*70)
    print("Data Preprocessing Complete!")
    print("="*70 + "\n")
    
    return X_train, X_test, y_train, y_test, feature_names


def load_preprocessed_data():
    """
    Load previously preprocessed data.
    
    Returns:
    --------
    X_train, X_test, y_train, y_test : numpy arrays
        Training and testing data splits
    feature_names : list
        Names of the features
    """
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'preprocessed_data.npz')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Preprocessed data not found at {data_path}. Run load_and_preprocess_data() first.")
    
    data = np.load(data_path, allow_pickle=True)
    return (data['X_train'], data['X_test'], 
            data['y_train'], data['y_test'], 
            data['feature_names'])


if __name__ == "__main__":
    # Run preprocessing
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data()
    
    print("Preprocessing script executed successfully!")
    print("Data is ready for model training.")
