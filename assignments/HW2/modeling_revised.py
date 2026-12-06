# SARVIN MOOSAVI MOGHADDAM - 402102516
# Assignment 2: Regression and Classification with Overfitting Check

# I'm using the same dataset from Assignment 1 that I already cleaned.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import f1_score as f1_multiclass
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

# Load and Clean Data
# This is my cleaned dataset from Assignment 1.

print("\n[1] Loading cleaned data...")
df = pd.read_csv('warehouse_cleaned_final.csv')
print(f"Shape: {df.shape}")

print("\n[2] Cleaning...")

# replacing any infinity values with NaN and dropping them
df = df.replace([np.inf, -np.inf], np.nan).dropna()
print(f"New shape: {df.shape}")

# Define Features and Targets
print("\n[3] Defining targets...")

# Excluded Columns from Features
exclude_cols = ['Product ID', 'Product Name', 'Last Restocked', 'Year', 'Month', 'Day', 
                'date_exists', 'Price', 'Status', 'Category']
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = df[feature_cols]

# For regression
y_reg = df['Price']

# For binary classification
# Encding 1 for Electron and 0 for everything else
y_bin = (df['Category'] == 0).astype(int)

# For multiclass
y_multi = df['Category']

print(f"    Features: {X.shape[1]}, Samples: {X.shape[0]}")
print(f"    Binary: {y_bin.sum()} Electron, {len(y_bin)-y_bin.sum()} Other")
print(f"    Multiclass: {dict(y_multi.value_counts().sort_index())}")

# Train-Test Split
# Splitting the data
print("\n[4] Splitting data...")

X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.25, random_state=42
)

# Using the exact same split for binary and multiclass so results are comparable
_, _, y_train_bin, y_test_bin = train_test_split(
    X, y_bin, test_size=0.25, random_state=42
)

_, _, y_train_multi, y_test_multi = train_test_split(
    X, y_multi, test_size=0.25, random_state=42
)

print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# Standard Scaler: It puts all features on the same scale so distance-based models don't get confused
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Regression w/ Overfitting Check
# Predicting product prices using different regression models

def mape(y_true, y_pred):
    """Mean Absolute Percentage Error - average prediction error as a percentage"""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def eval_reg_cv(model, model_name, X_train, y_train, X_test, y_test):
    # Cross-validation on training data 
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # The Overfit Gap
    # Negative gap means overfitting
    return {
        'Model': model_name,
        'CV R² Mean': cv_scores.mean(),
        'CV R² Std': cv_scores.std(),
        'Test R²': r2_score(y_test, y_pred),
        'Test MSE': mean_squared_error(y_test, y_pred),
        'Test MAE': mean_absolute_error(y_test, y_pred),
        'Test MAPE': mape(y_test, y_pred),
        'Overfit Gap': cv_scores.mean() - r2_score(y_test, y_pred)
    }

reg_results = []

print("\nLinear Regression...")
reg_results.append(eval_reg_cv(LinearRegression(), 'Linear Regression',
                                               X_train, y_train_reg, X_test, y_test_reg))
print(f"Test R²: {reg_results[-1]['Test R²']:.4f}, CV R²: {reg_results[-1]['CV R² Mean']:.4f}")

print("\nRidge Regression (alpha=1.0)...")
reg_results.append(eval_reg_cv(Ridge(alpha=1.0), 'Ridge',
                                               X_train, y_train_reg, X_test, y_test_reg))
print(f"Test R²: {reg_results[-1]['Test R²']:.4f}, CV R²: {reg_results[-1]['CV R² Mean']:.4f}")

print("\nLASSO Regression (alpha=0.01)...")
# LASSO can completely zero out coefficients
reg_results.append(eval_reg_cv(Lasso(alpha=0.01, max_iter=5000), 'LASSO',
                                               X_train, y_train_reg, X_test, y_test_reg))
print(f"Test R²: {reg_results[-1]['Test R²']:.4f}, CV R²: {reg_results[-1]['CV R² Mean']:.4f}")

print("\nDecision Tree 3 depth max...")
reg_results.append(eval_reg_cv(DecisionTreeRegressor(max_depth=3, random_state=42), 
                                               'Decision Tree (d=3)', X_train, y_train_reg, X_test, y_test_reg))
print(f"Test R²: {reg_results[-1]['Test R²']:.4f}, CV R²: {reg_results[-1]['CV R² Mean']:.4f}")

print("\nDecision Tree 10 depth max...")
reg_results.append(eval_reg_cv(DecisionTreeRegressor(max_depth=10, random_state=42), 
                                               'Decision Tree (d=10)', X_train, y_train_reg, X_test, y_test_reg))
print(f"Test R²: {reg_results[-1]['Test R²']:.4f}, CV R²: {reg_results[-1]['CV R² Mean']:.4f}")

print("\n" + "-"*60)
print("Regression Results Summary")
print("-"*60)
reg_df = pd.DataFrame(reg_results)
print(reg_df[['Model', 'Test R²', 'CV R² Mean', 'Overfit Gap']].to_string(index=False))

best_reg = reg_df.loc[reg_df['Test R²'].idxmax(), 'Model']
print(f"\n Best Regression Model: {best_reg}")

# BINARY CLASSIFICATION WITH STANDARDIZATION AND CV

def eval_bin_cv(model, model_name, X_train, y_train, X_test, y_test):
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    return {
        'Model': model_name,
        'CV F1 Mean': cv_scores.mean(),
        'CV F1 Std': cv_scores.std(),
        'Test F1': f1_score(y_test, y_pred),
        'Test Accuracy': accuracy_score(y_test, y_pred),
        'Test Precision': precision_score(y_test, y_pred),
        'Test Recall': recall_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0,
        'Overfit Gap': cv_scores.mean() - f1_score(y_test, y_pred)
    }

bin_results = []

print("\nLogistic Regression...")
# Log Regression with scalling
log_reg = LogisticRegression(max_iter=1000, random_state=42)
bin_results.append(eval_bin_cv(log_reg, 'Logistic Regression',
                                           X_train_scaled, y_train_bin, X_test_scaled, y_test_bin))
print(f"Test F1: {bin_results[-1]['Test F1']:.4f}, CV F1: {bin_results[-1]['CV F1 Mean']:.4f}")

print("\nKNN with k=3...")
# Small K
knn = KNeighborsClassifier(n_neighbors=3)
bin_results.append(eval_bin_cv(knn, 'KNN (k=3)',
                                           X_train_scaled, y_train_bin, X_test_scaled, y_test_bin))
print(f"Test F1: {bin_results[-1]['Test F1']:.4f}, CV F1: {bin_results[-1]['CV F1 Mean']:.4f}")

print("\nKNN with k=7...")
# Larger k
knn7 = KNeighborsClassifier(n_neighbors=7)
bin_results.append(eval_bin_cv(knn7, 'KNN (k=7)',
                                           X_train_scaled, y_train_bin, X_test_scaled, y_test_bin))
print(f"Test F1: {bin_results[-1]['Test F1']:.4f}, CV F1: {bin_results[-1]['CV F1 Mean']:.4f}")

print("\nDecision Tree (max_depth=3)...")
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
bin_results.append(eval_bin_cv(dt, 'Decision Tree (d=3)',
                                           X_train, y_train_bin, X_test, y_test_bin))
print(f"Test F1: {bin_results[-1]['Test F1']:.4f}, CV F1: {bin_results[-1]['CV F1 Mean']:.4f}")

print("\nDecision Tree (max_depth=10)...")
dt_deep = DecisionTreeClassifier(max_depth=10, random_state=42)
bin_results.append(eval_bin_cv(dt_deep, 'Decision Tree (d=10)',
                                           X_train, y_train_bin, X_test, y_test_bin))
print(f"Test F1: {bin_results[-1]['Test F1']:.4f}, CV F1: {bin_results[-1]['CV F1 Mean']:.4f}")

print("\nRandom Forest...")
# Ensemble method
rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
bin_results.append(eval_bin_cv(rf, 'Random Forest',
                                           X_train, y_train_bin, X_test, y_test_bin))
print(f"Test F1: {bin_results[-1]['Test F1']:.4f}, CV F1: {bin_results[-1]['CV F1 Mean']:.4f}")

print("BINARY CLASSIFICATION RESULTS SUMMARY")
print("-"*60)
bin_df = pd.DataFrame(bin_results)
print(bin_df[['Model', 'Test F1', 'CV F1 Mean', 'Overfit Gap']].to_string(index=False))

best_bin = bin_df.loc[bin_df['Test F1'].idxmax(), 'Model']
print(f"\n Best Binary Classifier: {best_bin}")

# MULTICLASS CLASSIFICATION WITH CV

def eval_multi_cv(model, model_name, X_train, y_train, X_test, y_test):
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1_macro')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    return {
        'Model': model_name,
        'CV Macro F1 Mean': cv_scores.mean(),
        'CV Macro F1 Std': cv_scores.std(),
        'Test Macro F1': f1_multiclass(y_test, y_pred, average='macro'),
        'Test Weighted F1': f1_multiclass(y_test, y_pred, average='weighted'),
        'Test Accuracy': accuracy_score(y_test, y_pred),
        'Overfit Gap': cv_scores.mean() - f1_multiclass(y_test, y_pred, average='macro')
    }

multi_results = []

print("\nLogistic Regression OVR (with standardization)...")
# One-vs-Rest strategy
lr_multi = OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=42))
multi_results.append(eval_multi_cv(lr_multi, 'Logistic Regression OVR',
                                                  X_train_scaled, y_train_multi, X_test_scaled, y_test_multi))
print(f"Test Macro F1: {multi_results[-1]['Test Macro F1']:.4f}, CV Macro F1: {multi_results[-1]['CV Macro F1 Mean']:.4f}")

print("\nKNN with k=3...")
knn_multi = KNeighborsClassifier(n_neighbors=3)
multi_results.append(eval_multi_cv(knn_multi, 'KNN (k=3)',
                                                  X_train_scaled, y_train_multi, X_test_scaled, y_test_multi))
print(f"Test Macro F1: {multi_results[-1]['Test Macro F1']:.4f}, CV Macro F1: {multi_results[-1]['CV Macro F1 Mean']:.4f}")

print("\nKNN with k=7...")
knn7_multi = KNeighborsClassifier(n_neighbors=7)
multi_results.append(eval_multi_cv(knn7_multi, 'KNN (k=7)',
                                                  X_train_scaled, y_train_multi, X_test_scaled, y_test_multi))
print(f"Test Macro F1: {multi_results[-1]['Test Macro F1']:.4f}, CV Macro F1: {multi_results[-1]['CV Macro F1 Mean']:.4f}")

print("\nDecision Tree (max_depth=3)...")
dt_multi = DecisionTreeClassifier(max_depth=3, random_state=42)
multi_results.append(eval_multi_cv(dt_multi, 'Decision Tree (d=3)',
                                                  X_train, y_train_multi, X_test, y_test_multi))
print(f"Test Macro F1: {multi_results[-1]['Test Macro F1']:.4f}, CV Macro F1: {multi_results[-1]['CV Macro F1 Mean']:.4f}")

print("\nDecision Tree (max_depth=10)...")
dt_deep_multi = DecisionTreeClassifier(max_depth=10, random_state=42)
multi_results.append(eval_multi_cv(dt_deep_multi, 'Decision Tree (d=10)',
                                                  X_train, y_train_multi, X_test, y_test_multi))
print(f"Test Macro F1: {multi_results[-1]['Test Macro F1']:.4f}, CV Macro F1: {multi_results[-1]['CV Macro F1 Mean']:.4f}")

print("\nRandom Forest...")
rf_multi = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
multi_results.append(eval_multi_cv(rf_multi, 'Random Forest',
                                                  X_train, y_train_multi, X_test, y_test_multi))
print(f"Test Macro F1: {multi_results[-1]['Test Macro F1']:.4f}, CV Macro F1: {multi_results[-1]['CV Macro F1 Mean']:.4f}")


print("MULTICLASS CLASSIFICATION RESULTS SUMMARY (With Cross-Validation)")
print("-"*60)
multi_df = pd.DataFrame(multi_results)
print(multi_df[['Model', 'Test Macro F1', 'CV Macro F1 Mean', 'Overfit Gap']].to_string(index=False))

best_multi = multi_df.loc[multi_df['Test Macro F1'].idxmax(), 'Model']
print(f"\n Best Multiclass Classifier: {best_multi}")

# Overfitting Check
def overfit_check(gap, model_name):
    if gap < -0.1:
        return f"{model_name} Overfitted. Gap={gap:.4f}"
    elif gap > 0.05:
        return f"{model_name} Underfitted Gap={gap:.4f}"
    else:
        return f"{model_name} Fitted (Gap={gap:.4f})"

print("\Regression")
for _, row in reg_df.iterrows():
    print(f"{overfit_check(row['Overfit Gap'], row['Model'])}")

print("\Binary Classification")
for _, row in bin_df.iterrows():
    print(f"{overfit_check(row['Overfit Gap'], row['Model'])}")

print("\nMulticlass Classification")
for _, row in multi_df.iterrows():
    print(f"{overfit_check(row['Overfit Gap'], row['Model'])}")



print("\nRegression Questions")
print("="*60)

print("""
      
Q1
R² Score is the best metric for this dataset because:
1. R² gives a clear picture of how much variance in prices is explained by the features
2. Unlike MSE or MAE, R² is scale-independent 
3. MAPE can be misleading when prices are close to zero 
4. With R²=1.00 achieved, I know the model perfectly predicts prices 
5. R² is also great for comparing different models on the same dataset

Q2
1. Linear Regression: Best when relationships are truly linear and features aren't highly correlated.
  Simple, interpretable, works well as a baseline model.

2. Ridge Regression (L2): Preferable when you have many correlated features. Shrinks coefficients
  but doesn't force them to zero. Great when all features are somewhat useful.

3. LASSO Regression (L1): Best when you suspect only a few features actually matter.
  Can completely zero out unimportant features - acts as feature selection.

4. Kernel Regression: Use when relationships between features and target are non-linear.
  Maps data to higher dimensions to capture complex patterns, but can be computationally expensive.

Q3
The kernel trick is a mathematical way that lets us work in high-dimensional
spaces without actually computing the coordinates in that space. Instead of transforming
all data points, it just computes pairwise similarities using a kernel function (like RBF). The kernel trick allows linear
regression models to capture these non-linear patterns by implicitly mapping data to
a space where the relationship becomes linear without all without the massive computational
cost of explicit transformation.

""")

print("Binary Classification Questions")

print("""

Q1
F1-Score is the best metric for this dataset since:
1. The dataset is imbalanced
2. Accuracy would be misleading because predicting "Other" for everything gives 75% accuracy
3. F1-Score balances Precision and Recall 

Q2

1. Limit max_depth: Restricts how many times the tree can split
2. min_samples_split: Minimum samples required to split a node. Higher values prevent
   the tree from learning very specific patterns that might just be noise.
3. min_samples_leaf: Minimum samples that must remain in leaf nodes. Forces the tree to
   make more general decisions rather than creating tiny leaves for single outliers.

Q3
Linear SVM assumes data is linearly separable in the original feature space. Also saster to train and predict, especially with many features as well as it works well for high-dimensional data (like text classification)
Also the decision boundary is a straight line.
But Kernel SVM can find non-linear decision boundaries by mapping data to higher dimensions and is more flexible and powerful for complex patterns. It is better for smaller datasets with complex relationships.
      
""")


print("Multiclass Classification Questrions")

print("""

Q1
Macro F1-Score is the best metric for multiclass classification.
- Those 4 classes are fairly balanced 
- Macro F1 gives equal weight to all classes, regardless of their size
- This prevents the model from focusing only on the largest class
- Weighted F1 would also give more importance to larger classes

Q2
KNN for multi-label:
- After finding k nearest neighbors, It looks at all their labels
- Each label is predicted independently using majority voting among neighbors
- A sample can receive multiple labels if enough neighbors have each label
- The threshold for each label can be adjusted (at least 3 neighbors have label X)

Decision Trees for multi-label:
- Create multiple output leaves instead of single class predictions
- Each leaf stores a probability distribution over ALL labels
- At prediction time, all labels above a threshold are assigned
- This creates a "multi-output" decision tree (DecisionTreeClassifier with multi-output)

Both methods treat each label prediction as separate but sharing the same feature space.

Q3
Hamming Loss (or Jaccard Index) would be best. Here's why:
- Each player can belong to multiple classes (played for national team AND had knee injuries)
- Traditional accuracy fails because a player could be 2/4 correct (50%) but not fully wrong
- Hamming Loss = fraction of incorrect labels out of total label predictions
- For example: A player has {1,3} but model predicts {1,4}
  Wrong predictions: missing class 3, incorrectly added class 4 → 2 errors out of 4 = 0.5 loss
- Jaccard Index = intersection/union of true and predicted sets
- Both metrics handle the overlapping, multi-label nature of the problem perfectly

""")


print("Bonus Questions")

print("""

Q1
- Bias: Error from wrong assumptions (underfitting). Simple models like Linear Regression have high bias.
- Variance: Error from sensitivity to training data (overfitting). Complex models like Deep Trees have high variance.
- As model complexity increases, bias decreases but variance increases


Q2
Kernel regression outperforms linear when the true relationship is non-linear.
However, kernel methods can overfit on small datasets and are computationally expensive.

Q3
L1 (LASSO):
- Can shrink coefficients completely to zero
- Does feature selection automatically
- Works better when only a few features are truly important
- Good for high-dimensional data with many irrelevant features
- Less stable with correlated features (picks one randomly)

L2 (Ridge):
- Shrinks coefficients toward zero but never exactly zero
- Keeps all features but reduces their impact
- Works better when all features contribute somewhat
- More stable with correlated features (distributes coefficient evenly)
- Better for prediction when many small-to-medium effects exist


Q4
MAPE breaks down when actual values are close to zero.
- Even one zero value can blow up the entire metric
- Also gives asymmetric penalties: over-predicting vs under-predicting are treated differently
- For prices near zero, MAPE becomes meaningless
- Better alternatives: SMAPE (Symmetric MAPE) or MASE (Mean Absolute Scaled Error)

Q5
- Linear Regression: Very sensitive. Squared error magnifies outlier impact significantly.
- Ridge: Still sensitive but less due to coefficient shrinkage.
- LASSO: More robust than Linear but can still be affected.
- Decision Trees: Very robust! Splits are based on order, not absolute values.
  An outlier far to the right doesn't change median splits.
- Tree-based models naturally handle outliers without special treatment.

Q6
- Accuracy becomes useless: predicting majority class gives "high accuracy" but fails at the actual task
- Example: 95% class A, 5% class B → always predicting A gives 95% accuracy but 0% recall for B
- Precision and Recall unaffected by imbalance when calculated correctly
- F1-Score balances them and is robust
- ROC-AUC is also robust but can be overly optimistic

      
Q7
Small K:
- Low bias, high variance
- Sensitive to noise and outliers
- Decision boundary becomes very irregular
- Can perfectly fit training data (overfitting)

Large K:
- High bias, low variance
- Decision boundary becomes very smooth
- Underfits if K is too large
- Essentially predicts the global majority

Optimal K balances this tradeoff. For my dataset, k=3 worked better than k=7,

Q8
Trees overfit easily because:
- They can keep splitting until every leaf is pure
- Can create extremely specific rules that only apply to single training examples
- No natural stopping point unlike linear models with regularization

Why max_depth isn't enough:
- Depth only controls number of splits, not the "specificity" of conditions
- A deep but narrow tree might still overfit
- Other hyperparameters matter: min_samples_split, min_samples_leaf, max_features

How pruning works:
- Build the full tree first (let it overfit)
- Then remove branches that don't improve validation performance
- Cost-complexity pruning: penalize trees with more leaves
- Cross-validation to find optimal pruning level

Q9
- Decision Trees naturally rank features by importance
- Features used higher in the tree are more important (they split more data)
- Random Forest averages importance across many trees
- They detect interactions between features automatically
- Non-linear relationships don't need preprocessing
- Scale-invariant: normalization doesn't affect feature importance
- This makes trees perfect for initial feature exploration before using linear models

Q10
Micro F1:
- Aggregates all predictions globally (total TP, FP, FN across all classes)
- Favors large classes (they dominate the counts)
- Good when class distribution is balanced or you care about per-instance performance

Macro F1:
- Calculates F1 per class, then averages (equal weight to each class)
- Better for imbalanced datasets when each class matters equally
- Can be misleading if some classes have very few samples

Weighted F1:
- Like macro but weights by class support (number of samples)
- Balances between micro and macro
- Good default choice when unsure

Macro F1 misleading when tiny classes have extremely noisy metrics due to few samples.
Weighted F1 misleading when you genuinely care about rare classes equally to common ones.

Q11
Multiclass: Each sample belongs to exactly ONE category out of K possible.

Multi-label: Each sample can belong to ANY number of categories (0 to K).

Fundamental differences:
- Output space: Single label vs subset of labels
- Loss functions: Cross-entropy vs Binary cross-entropy per label
- Metrics: Accuracy/F1 vs Hamming loss/Jaccard
- Prediction: Softmax (sums to 1) vs Sigmoid (independent probabilities)
- Thresholding: argmax vs separate threshold per label (often 0.5)

KNN extends by voting on each label independently. Decision Trees extend by having
multiple outputs per leaf (probability vector).

Q12
Increasing Precision often decreases Recall, and vice versa. Tradeoff controlled by decision threshold in probabilistic models. F1-Score balances both as harmonic mean.

Q13
ROC Curve since plots True Positive Rate vs False Positive Rate""")