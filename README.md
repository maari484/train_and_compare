# Train and Compare ML Models

A simple Python project that trains three classification models on the Iris dataset and compares their accuracy using scikit-learn.

## Models Used
- K-Nearest Neighbors (KNN) with StandardScaler (`n_neighbors=5`)
- Decision Tree (`max_depth=3`)
- Random Forest (`n_estimators=100`)

## Dataset
Iris dataset (built into scikit-learn), split 80% training and 20% testing (`random_state=42`).

## Requirements
- Python 3.12
- scikit-learn

```bash
pip install scikit-learn
```

## How to Run
```bash
python main.py
```
Or open `main.py` in IDLE and press F5.

## Sample Output
```
KNN 0.9666666666666667
Decision Tree 1.0
Random Forest 1.0
```

## How It Works
1. Load the Iris dataset
2. Split into training and testing sets
3. Train each model using `fit()`
4. Predict on test data using `predict()`
5. Evaluate using `accuracy_score()`

## Experiment
Change `n_neighbors` in KNN (e.g., 3 or 9) and observe how the accuracy changes.

## Author
Your Name
