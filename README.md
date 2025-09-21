# NeuraVia Assignment - Electricity Load Forecasting with GRU Neural Networks

## Overview

This project implements a **Gated Recurrent Unit (GRU)** neural network for electricity load forecasting using the UCI ElectricityLoadDiagrams20112014 dataset. The model predicts short-term electricity consumption patterns for the Portuguese electricity grid.

## Key Features

- **High Performance**: Achieves 2.30% MAPE and R²=0.9892
- **Efficient Architecture**: Lightweight 2-layer GRU with 87,617 parameters
- **Production Ready**: Complete training pipeline with model persistence
- **Comprehensive Analysis**: 7 visualization charts for performance evaluation

## Dataset

- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/ElectricityLoadDiagrams20112014)
- **Coverage**: Portugal electricity grid (2012-2014)
- **Resolution**: 15-minute intervals (96 measurements/day)
- **Approach**: Total consumption aggregation for improved signal quality

### Dataset Setup

**Note**: The dataset files are not included in this repository due to GitHub's file size limits.

To run the analysis:
1. Download the dataset from [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/ElectricityLoadDiagrams20112014)
2. Extract `LD2011_2014.txt` to the project root directory
3. The notebook will automatically load and process the data

## Model Architecture

- **Input**: 96 time steps (24 hours of consumption data)
- **Layer 1**: GRU (128 units) + Dropout (20%)
- **Layer 2**: GRU (64 units) + Dropout (20%)
- **Output**: Dense layer (1 unit, linear activation)
- **Training**: Adam optimizer, Early stopping, Learning rate reduction

## Performance Metrics

| Metric | Value |
|--------|-------|
| MAPE | 2.30% |
| MAE | 4,893.6 kW |
| RMSE | 7,423.7 kW |
| R² Score | 0.9892 |
| Training Time | ~22 minutes |

## Files Structure

```
├── electricity_data_exploration.ipynb  # Main analysis notebook
├── electricity_gru_model.keras        # Trained model
├── electricity_scaler.pkl             # Data scaler
├── electricity_metadata.pkl           # Model metadata
├── README.md                          # This file
└── LD2011_2014.txt                    # Dataset (download separately)
```

## Quick Start

1. Open `electricity_data_exploration.ipynb`
2. Run all cells to reproduce the analysis
3. Model files are saved automatically for future use

## Technical Highlights

- **Separate Scaling**: Uses distinct scalers for input sequences and targets
- **Time Series Integrity**: Temporal splitting prevents data leakage
- **Robust Training**: Callbacks for early stopping and learning rate adaptation
- **Comprehensive Evaluation**: Multiple visualization types for model analysis

## Visualization Suite

1. **Training History** - Loss and MAE convergence
2. **Predictions vs Actual** - Model accuracy visualization
3. **Correlation Analysis** - Scatter plot with R² calculation
4. **Error Distribution** - Statistical error analysis
5. **Hourly Performance** - Time-of-day accuracy patterns
6. **Residual Analysis** - Model bias detection
7. **Weekly Pattern** - Long-term performance assessment

## Requirements

- Python 3.8+
- TensorFlow/Keras
- NumPy, Pandas
- Scikit-learn
- Matplotlib
- Joblib

## Author

Developed for NeuraVia Assignment - Advanced Time Series Forecasting with Deep Learning