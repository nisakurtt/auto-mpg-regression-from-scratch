# Auto MPG Regression from Scratch

A feedforward neural network built with NumPy to predict automobile fuel efficiency in miles per gallon (MPG). This project was originally developed for an Artificial Neural Networks course and demonstrates the implementation of regression, forward propagation, backpropagation, and gradient descent without a deep learning framework.

## Dataset

The project uses the [UCI Auto MPG dataset](https://archive.ics.uci.edu/dataset/9/auto-mpg).

- 398 original records; 392 after removing six records with missing horsepower values.
- Target: fuel efficiency (MPG).
- Six input features: displacement, horsepower, weight, acceleration, model year, and origin.
- Train/test split: 313 / 79 samples, using a fixed random seed (42).
- Input and target min-max scaling are fitted on the training set only.

The original data is included under its [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). See [dataset attribution](data/README.md).

## Model

The model is a fully connected neural network with one hidden layer.

```text
6 input features --> 24 hidden units (sigmoid) --> 1 output (linear)
```

| Setting | Value |
|---|---:|
| Hidden units | 24 |
| Hidden activation | Sigmoid |
| Output activation | Linear |
| Training loss | Half mean squared error |
| Optimizer | Full-batch gradient descent |
| Learning rate | 0.08 |
| Epochs | 12,000 |
| Random seed | 42 |

All weight initialization, forward passes, gradients, parameter updates, and regression metrics are implemented directly in NumPy. Pandas is used for data processing and Matplotlib for visualizations.

## Results

Results were reproduced by running the original model with the configuration above. Predictions are transformed back to the original MPG scale before evaluation.

| Metric | Training set | Test set |
|---|---:|---:|
| MSE (MPG²) | 10.7411 | 14.7280 |
| RMSE (MPG) | 3.2774 | 3.8377 |
| MAE (MPG) | 2.4622 | 2.6740 |
| R² | 0.8180 | 0.7670 |

On the held-out test split, the model's average absolute prediction error is 2.67 MPG, and its R² is 0.767.

### Actual vs. predicted MPG

![Actual and predicted MPG on the test set](outputs/actual_vs_predicted.png)

### Training convergence

![Training loss over 12,000 epochs](outputs/loss_curve.png)

Additional analysis: [residual plot](outputs/residual_plot.png) · [correlation matrix](outputs/correlation_heatmap.png) · [test predictions](outputs/test_predictions.csv) · [metrics](outputs/metrics_summary.txt)

## Getting started

Tested with Python 3.12.16 and the pinned dependency versions in requirements.txt. Open a terminal in the project directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

On Windows PowerShell, activate using `.\.venv\Scripts\Activate.ps1` instead of the `source` command. If your system uses `python3` rather than `python`, use that command to create the environment.

The script saves evaluation metrics, test predictions, and four plots in `outputs/`.

### Run the tests

```bash
python -m unittest discover -v
```

The tests cover dataset loading and splitting, min-max scaling, regression metrics, and a finite-difference check of the backpropagation gradients.

## Repository structure

```text
auto-mpg-regression-from-scratch/
├── data/              # Source dataset and attribution
├── outputs/           # Reproduced figures and evaluation results
├── tests/             # Unit tests
├── train.py           # Data processing, NumPy model, training and evaluation
├── requirements.txt
└── README.md
```

## Limitations and next steps

- The experiment uses one fixed train/test split and no separate validation set or cross-validation.
- The original six-feature configuration excludes cylinder count and treats the origin category as a numeric input.
- A linear regression baseline, one-hot encoding of origin, and cross-validation would help evaluate whether the neural network provides a meaningful improvement.
- This is a small historical dataset; results should not be interpreted as performance on modern vehicles.

## Author

Nisa Nur Kurt · Artificial Intelligence and Data Engineering, Atatürk University
