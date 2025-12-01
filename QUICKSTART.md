# Quick Start Guide

## Installation & Setup

### 1. Install Dependencies
```bash
cd C:\Users\pulki\OneDrive\Desktop\BTP
pip install -r requirements.txt
```

### 2. Verify Directory Structure
```
BTP/
├── src/          # Source code
├── data/         # Dataset
├── results/      # Output files
├── models/       # Saved models  
├── plots/        # Visualizations
└── docs/         # Documentation
```

## Running the Project

### Option A: Run Everything (Recommended)
```bash
python src/run_all.py
```
**Time**: ~5-10 minutes  
**Output**: All results, plots, and comparisons

### Option B: Run Step-by-Step

#### Step 1: Preprocess Data
```bash
python src/data_preprocessing.py
```

#### Step 2: Run Individual Models
```bash
python src/models/model_1_linear_regression.py
python src/models/model_2_random_forest.py
python src/models/model_3_xgboost_default.py
python src/models/model_4_xgboost_tuned.py
python src/models/model_5_mlp_optimized.py
```

#### Step 3: Compare Results
```bash
python src/compare_all_models.py
```

## View Results

### Key Files to Check
1. **`results/model_comparison_results.csv`** - Metrics table
2. **`plots/comparison_r2_scores.png`** - Visual comparison
3. **`results/comprehensive_comparison.json`** - Detailed results

### Best Model
The **MLP (Optimized)** model achieved:
- Testing R²: **0.6471**
- Testing RMSE: **52.90**
- Location: `models/model_5_mlp_optimized.keras`

## Common Issues

**Error: Module not found**
```bash
pip install -r requirements.txt
```

**Error: File not found**
- Ensure you're in the BTP directory
- Check that `data/Mega Database for AI.xlsx` exists

**TensorFlow CPU warnings**
- These are informational, project works fine without GPU

## Next Steps

1. ✅ Review `results/model_comparison_results.csv`
2. ✅ Check visualizations in `plots/`
3. ✅ Read `README.md` for detailed documentation
4. ✅ Use saved MLP model for predictions

---

**Need help?** Check the full README.md or docs/methodology.md
