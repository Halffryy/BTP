# Project Methodology

## Research Framework

This project implements a systematic approach to predicting liquefaction potential using machine learning, following established geotechnical research methodology.

## Data Collection & Preparation

### Source Dataset
- **Name**: Mega Database for AI
- **Format**: Excel (.xlsx)
- **Domain**: Geotechnical Engineering
- **Purpose**: Laboratory/field measurements of soil liquefaction behavior

### Data Structure
The dataset contains measurements from liquefaction testing with:
- Multi-layer soil configurations
- Cyclic loading test results
- Soil density measurements
- Geometric parameters

### Preprocessing Steps

1. **Header Extraction**
   - Skip metadata rows (0-1)
   - Extract column headers from row 3 (index 2)
   - Validate column mapping

2. **Feature Selection**
   - Extract 5 specific input features (X1-X5)
   - Extract target variable (Ncyc,L)
   - Columns selected based on geotechnical significance

3. **Data Cleaning**
   - Remove rows with null values
   - Force numeric type conversion
   - Validate data ranges

4. **Train-Test Split**
   - Ratio: 80% training, 20% testing
   - Method: Random stratified split
   - Random seed: 42 (for reproducibility)

## Model Selection Rationale

### Model 1: Linear Regression
- **Purpose**: Establish baseline performance
- **Assumption**: Linear relationship between features and target
- **Advantage**: Interpretability, fast training
- **Expected**: Underfit complex relationships

### Model 2: Random Forest
- **Purpose**: Capture non-linear patterns using ensemble
- **Method**: Bootstrap aggregating of decision trees
- **Hyperparameters**: 100 estimators, full depth
- **Advantage**: Feature importance analysis, robust to outliers

### Model 3: XGBoost (Default)
- **Purpose**: Demonstrate gradient boosting without tuning
- **Expected Behavior**: High training performance, potential overfitting
- **Learning**: Shows importance of regularization

### Model 4: XGBoost (Tuned)
- **Purpose**: Optimized gradient boosting with regularization
- **Tuning Strategy**:
  - Reduce max_depth → limit model complexity
  - Lower learning_rate → gradual optimization
  - Enable subsampling → prevent overfitting
  - Feature sampling → reduce correlation
- **Goal**: Balance bias-variance tradeoff

### Model 5: MLP Neural Network
- **Purpose**: Non-linear function approximation using deep learning
- **Architecture Selection**:
  - Input: 5 features (matches problem dimensionality)
  - Hidden: 5 nodes (based on research paper recommendation)
  - Activation: ReLU (prevents vanishing gradients)
  - Output: 1 node (regression)
- **Training Strategy**:
  - Max epochs: 6,500
  - Early stopping: Prevents overfitting
  - Validation split: 15% of training data
  - Optimizer: Adam (adaptive learning rates)

## Evaluation Framework

### Metrics Selected

1. **MSE (Mean Squared Error)**
   - Measures average squared prediction error
   - Penalizes large errors heavily
   - Unit: (cycles)²

2. **R² (Coefficient of Determination)**
   - Proportion of variance explained
   - Range: 0 (poor) to 1 (perfect)
   - Interpretable performance measure

3. **RMSE (Root Mean Squared Error)**
   - Square root of MSE
   - Same units as target variable
   - Easier to interpret than MSE

### Why Both Training and Testing?

- **Training Metrics**: Model's fit to known data
- **Testing Metrics**: Generalization to unseen data
- **Gap Analysis**: Detect overfitting (train >> test indicates overfitting)

## Visualization Strategy

### Prediction Plots
- **Purpose**: Assess prediction accuracy visually
- **Format**: Scatter plot (actual vs predicted)
- **Ideal**: Points along diagonal (perfect prediction line)

### Residual Analysis
- **Purpose**: Identify systematic errors  
- **Components**:
  - Residual scatter: Check for patterns
  - Residual distribution: Verify normality assumption
- **Ideal**: Random scatter around zero, normal distribution

### Feature Importance
- **Applicable**: Tree-based models
- **Purpose**: Identify most influential features
- **Application**: Feature engineering, domain insights

### Training History
- **Applicable**: Neural networks
- **Purpose**: Monitor convergence and overfitting
- **Components**: Training vs validation loss over epochs

## Model Comparison Methodology

### Primary Criterion: Testing R²
- Prioritize generalization over training fit
- Highest testing R² indicates best model

### Secondary Criteria:
1. **Testing RMSE**: Lower is better
2. **Overfitting Gap**: Train R² - Test R² (lower is better)
3. **Training Efficiency**: Time to train, convergence

### Selection Process
1. Rank models by testing R²
2. Consider overfitting gap (< 0.10 preferred)
3. Evaluate practical considerations (inference speed, interpretability)
4. Select best overall model

## Reproducibility Measures

- **Random Seeds**: Fixed at 42 across all models
- **Data Split**: Single split used for all models
- **Dependencies**: Versioned in requirements.txt
- **Configuration**: Hyperparameters documented
- **Results**: All metrics and models saved

## Research Alignment

This project follows:
- Standard ML model development workflow
- Geotechnical engineering domain knowledge
- Academic research best practices
- Systematic comparison methodology

The 5-model approach ensures comprehensive evaluation across different algorithmic paradigms (linear, tree-based, gradient boosting, neural networks).
