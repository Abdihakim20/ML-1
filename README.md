# Assignment 1 - Exercise 2

This repository contains a small machine learning exercise that compares two classifiers on two classic datasets from scikit-learn:

- k-Nearest Neighbors (kNN)
- Support Vector Machine (SVM)

The script evaluates each model on:

- the Iris dataset
- the Wine dataset

It uses 10-fold cross-validation and reports the mean values for:

- Accuracy
- Precision (macro average)
- Recall (macro average)
- F1-score (macro average)

## Project Structure

```text
src/
  excercise2.py
```

## Requirements

Install the Python dependency below:

- scikit-learn

If you are using a virtual environment, activate it first before installing packages.

```bash
pip install scikit-learn
```

## How to Run

From the project root, run:

```bash
python src/excercise2.py
```

## What the Script Does

The script:

1. Loads the Iris and Wine datasets.
2. Tests kNN with different values of `k`.
3. Tests SVM with different kernels.
4. Prints the average cross-validation scores for each model-dataset combination.

## Output

For each model, the script prints results similar to:

- Accuracy
- Precision
- Recall
- F1-score

## Notes

- The file name is currently spelled `excercise2.py` in the repository.
- The script uses macro-averaged metrics because both datasets are multiclass classification problems.
