import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.inspection import permutation_importance


# ============================================================
# TASK 3 — LOAD DATA
# ============================================================

df = pd.read_csv("orders_dataset.csv")

print("Dataset shape:", df.shape)


# Separate features and target
X = df.drop(columns=["order_id", "returned"])
y = df["returned"]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# ============================================================
# TASK 3 — PREPROCESSING
# ============================================================

categorical_features = [
    "product_category",
    "payment_method"
]

numeric_features = [
    "price_inr",
    "discount_pct",
    "customer_tenure_days",
    "num_previous_orders",
    "num_previous_returns",
    "delivery_distance_km",
    "delivery_days",
    "is_weekend_order",
    "rating_given"
]


# Numeric preprocessing:
# 1. Median imputation
# 2. Standard scaling

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Categorical preprocessing:
# 1. Mode imputation
# 2. One-hot encoding

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine both preprocessing pipelines

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ============================================================
# TASK 4 — DUMMY CLASSIFIER BASELINE
# ============================================================

dummy_model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        DummyClassifier(
            strategy="most_frequent"
        )
    )
])


# Fit ONLY on training data
dummy_model.fit(X_train, y_train)


# Predict test data
dummy_predictions = dummy_model.predict(X_test)


# Metrics
dummy_accuracy = accuracy_score(
    y_test,
    dummy_predictions
)

dummy_f1 = f1_score(
    y_test,
    dummy_predictions,
    pos_label=1,
    zero_division=0
)


print("\n================================")
print("TASK 4 — DUMMY CLASSIFIER")
print("================================")

print(
    f"Accuracy: {dummy_accuracy:.4f}"
)

print(
    f"F1-score (returned=1): {dummy_f1:.4f}"
)

print("\nExpected:")
print("F1-score should be 0.0000")

# ============================================================
# TASK 5 — LOGISTIC REGRESSION
# ============================================================

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )
    )
])


# Train Logistic Regression
logistic_model.fit(X_train, y_train)


# Probability of returned=1
logistic_probabilities = logistic_model.predict_proba(
    X_test
)[:, 1]


# Default threshold = 0.5
logistic_predictions = (
    logistic_probabilities >= 0.5
).astype(int)


# Metrics at threshold 0.5
logistic_accuracy = accuracy_score(
    y_test,
    logistic_predictions
)

logistic_f1 = f1_score(
    y_test,
    logistic_predictions,
    pos_label=1
)

logistic_recall = recall_score(
    y_test,
    logistic_predictions,
    pos_label=1
)

logistic_precision = precision_score(
    y_test,
    logistic_predictions,
    pos_label=1
)

logistic_roc_auc = roc_auc_score(
    y_test,
    logistic_probabilities
)


print("\n================================")
print("TASK 5 — LOGISTIC REGRESSION")
print("================================")

print(
    f"Accuracy: {logistic_accuracy:.4f}"
)

print(
    f"F1-score: {logistic_f1:.4f}"
)

print(
    f"Recall: {logistic_recall:.4f}"
)

print(
    f"Precision: {logistic_precision:.4f}"
)

print(
    f"ROC-AUC: {logistic_roc_auc:.4f}"
)


# ============================================================
# THRESHOLD SWEEP
# ============================================================

threshold_results = []

thresholds = [
    round(x, 2)
    for x in __import__("numpy").arange(
        0.10,
        0.901,
        0.01
    )
]

for threshold in thresholds:

    predictions = (
        logistic_probabilities >= threshold
    ).astype(int)

    f1 = f1_score(
        y_test,
        predictions,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label=1,
        zero_division=0
    )

    precision = precision_score(
        y_test,
        predictions,
        pos_label=1,
        zero_division=0
    )

    threshold_results.append({
        "threshold": threshold,
        "f1": f1,
        "recall": recall,
        "precision": precision
    })


threshold_df = pd.DataFrame(
    threshold_results
)


# Find threshold with maximum F1
best_threshold_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]

best_threshold = best_threshold_row["threshold"]


print("\n================================")
print("LOGISTIC REGRESSION THRESHOLD SWEEP")
print("================================")

print(
    threshold_df.to_string(index=False)
)

print("\nBest threshold:")
print(
    f"Threshold: {best_threshold:.2f}"
)

print(
    f"F1: {best_threshold_row['f1']:.4f}"
)

print(
    f"Recall: {best_threshold_row['recall']:.4f}"
)

print(
    f"Precision: {best_threshold_row['precision']:.4f}"
)

# ============================================================
# TASK 6 — RANDOM FOREST + GRID SEARCH
# ============================================================

random_forest_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            class_weight="balanced",
            random_state=42
        )
    )
])


# Parameter grid required by the assignment
param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [6, 10, None]
}


# 5-fold Stratified Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# GridSearchCV
rf_grid = GridSearchCV(
    estimator=random_forest_pipeline,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    verbose=1
)


print("\n================================")
print("TASK 6 — RANDOM FOREST GRID SEARCH")
print("================================")

print("Starting GridSearchCV...")
print("This will test 6 parameter combinations × 5 folds.")


# Fit ONLY on training data
rf_grid.fit(X_train, y_train)


# Best model
best_rf_model = rf_grid.best_estimator_


print("\nBest parameters:")
print(rf_grid.best_params_)

print(
    f"\nBest cross-validated ROC-AUC: "
    f"{rf_grid.best_score_:.4f}"
)


# Evaluate winning model on untouched test set
rf_test_probabilities = best_rf_model.predict_proba(
    X_test
)[:, 1]


rf_test_roc_auc = roc_auc_score(
    y_test,
    rf_test_probabilities
)


print(
    f"Held-out test ROC-AUC: "
    f"{rf_test_roc_auc:.4f}"
)


print(
    f"Difference between CV and test ROC-AUC: "
    f"{abs(rf_grid.best_score_ - rf_test_roc_auc):.4f}"
)
# ============================================================
# TASK 7 — FEATURE IMPORTANCE + PERMUTATION IMPORTANCE
# ============================================================

# Get the fitted preprocessing pipeline
fitted_preprocessor = best_rf_model.named_steps["preprocessor"]

# Get feature names after preprocessing
feature_names = fitted_preprocessor.get_feature_names_out()

# Get the trained Random Forest
rf_classifier = best_rf_model.named_steps["classifier"]


# ------------------------------------------------------------
# 1. IMPURITY-BASED FEATURE IMPORTANCE
# ------------------------------------------------------------

impurity_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_classifier.feature_importances_
})

impurity_importance = impurity_importance.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)


print("\n================================")
print("TASK 7 — IMPURITY FEATURE IMPORTANCE")
print("================================")

print("\nTop 10 features:")

print(
    impurity_importance.head(10).to_string(
        index=False
    )
)


# ------------------------------------------------------------
# 2. PERMUTATION IMPORTANCE
# ------------------------------------------------------------

print("\nCalculating permutation importance...")
print("This may take a little time.")


# Transform the test set using the ALREADY-FITTED
# preprocessing pipeline.
X_test_transformed = fitted_preprocessor.transform(X_test)


permutation_result = permutation_importance(
    rf_classifier,
    X_test_transformed,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)


permutation_importance_df = pd.DataFrame({
    "feature": feature_names,
    "permutation_importance":
        permutation_result.importances_mean
})


permutation_importance_df = (
    permutation_importance_df
    .sort_values(
        "permutation_importance",
        ascending=False
    )
    .reset_index(drop=True)
)


print("\n================================")
print("PERMUTATION IMPORTANCE")
print("================================")

print("\nTop 10 features:")

print(
    permutation_importance_df.head(10).to_string(
        index=False
    )
)


# ------------------------------------------------------------
# 3. SIDE-BY-SIDE COMPARISON OF ORIGINAL TOP 5
# ------------------------------------------------------------

top5_features = (
    impurity_importance
    .head(5)["feature"]
    .tolist()
)


comparison = impurity_importance[
    impurity_importance["feature"].isin(top5_features)
][
    ["feature", "importance"]
].copy()


comparison = comparison.merge(
    permutation_importance_df,
    on="feature",
    how="left"
)


comparison["impurity_rank"] = (
    comparison["importance"]
    .rank(
        ascending=False,
        method="min"
    )
    .astype(int)
)

comparison["permutation_rank"] = (
    comparison["permutation_importance"]
    .rank(
        ascending=False,
        method="min"
    )
    .astype(int)
)

comparison = comparison.sort_values(
    "impurity_rank"
)


print("\n================================")
print("TOP-5 SIDE-BY-SIDE COMPARISON")
print("================================")

print(
    comparison[
        [
            "impurity_rank",
            "feature",
            "importance",
            "permutation_importance",
            "permutation_rank"
        ]
    ].to_string(index=False)
)
# ============================================================
# TASK 8 — SUBGROUP / ROOT-CAUSE ANALYSIS
# ============================================================

# Use the Random Forest's default 0.5 threshold
rf_test_predictions = (
    rf_test_probabilities >= 0.5
).astype(int)


# ------------------------------------------------------------
# PRODUCT CATEGORY PERFORMANCE
# ------------------------------------------------------------

category_results = []

for category in sorted(
    X_test["product_category"].unique()
):

    mask = (
        X_test["product_category"] == category
    )

    y_true_group = y_test.loc[mask]
    y_pred_group = rf_test_predictions[mask]

    recall = recall_score(
        y_true_group,
        y_pred_group,
        pos_label=1,
        zero_division=0
    )

    precision = precision_score(
        y_true_group,
        y_pred_group,
        pos_label=1,
        zero_division=0
    )

    category_results.append({
        "product_category": category,
        "recall": recall,
        "precision": precision,
        "n_orders": mask.sum()
    })


category_results_df = pd.DataFrame(
    category_results
)


print("\n================================")
print("TASK 8 — PRODUCT CATEGORY")
print("================================")

print(
    category_results_df.to_string(
        index=False
    )
)


# ------------------------------------------------------------
# PAYMENT METHOD PERFORMANCE
# ------------------------------------------------------------

payment_results = []

for payment in sorted(
    X_test["payment_method"].unique()
):

    mask = (
        X_test["payment_method"] == payment
    )

    y_true_group = y_test.loc[mask]
    y_pred_group = rf_test_predictions[mask]

    recall = recall_score(
        y_true_group,
        y_pred_group,
        pos_label=1,
        zero_division=0
    )

    precision = precision_score(
        y_true_group,
        y_pred_group,
        pos_label=1,
        zero_division=0
    )

    payment_results.append({
        "payment_method": payment,
        "recall": recall,
        "precision": precision,
        "n_orders": mask.sum()
    })


payment_results_df = pd.DataFrame(
    payment_results
)


print("\n================================")
print("TASK 8 — PAYMENT METHOD")
print("================================")

print(
    payment_results_df.to_string(
        index=False
    )
)
# ============================================================
# TASK 9 — RANDOM FOREST THRESHOLD + SAVE ARTIFACT
# ============================================================

# IMPORTANT:
# This threshold is calculated from the Random Forest's
# OWN predict_proba() output.
# Do NOT reuse the Logistic Regression threshold.

rf_threshold_results = []

rf_thresholds = [
    round(x, 2)
    for x in __import__("numpy").arange(
        0.10,
        0.901,
        0.01
    )
]

for threshold in rf_thresholds:

    predictions = (
        rf_test_probabilities >= threshold
    ).astype(int)

    f1 = f1_score(
        y_test,
        predictions,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label=1,
        zero_division=0
    )

    precision = precision_score(
        y_test,
        predictions,
        pos_label=1,
        zero_division=0
    )

    rf_threshold_results.append({
        "threshold": threshold,
        "f1": f1,
        "recall": recall,
        "precision": precision
    })


rf_threshold_df = pd.DataFrame(
    rf_threshold_results
)


# Find F1-maximising threshold
best_rf_threshold_row = rf_threshold_df.loc[
    rf_threshold_df["f1"].idxmax()
]

t_rf = best_rf_threshold_row["threshold"]


print("\n================================")
print("TASK 9 — RANDOM FOREST THRESHOLD")
print("================================")

print(
    rf_threshold_df.to_string(
        index=False
    )
)

print("\nRandom Forest F1-maximising threshold:")

print(
    f"t*_rf: {t_rf:.2f}"
)

print(
    f"F1: {best_rf_threshold_row['f1']:.4f}"
)

print(
    f"Recall: {best_rf_threshold_row['recall']:.4f}"
)

print(
    f"Precision: {best_rf_threshold_row['precision']:.4f}"
)


# ------------------------------------------------------------
# SAVE FINAL MODEL
# ------------------------------------------------------------

import os
import joblib


os.makedirs(
    "models",
    exist_ok=True
)


artifact = {
    "model": best_rf_model,
    "t_rf": float(t_rf)
}


joblib.dump(
    artifact,
    "models/return_risk_model.pkl"
)


print("\n================================")
print("FINAL MODEL SAVED")
print("================================")

print(
    "models/return_risk_model.pkl"
)

print(
    f"Saved Random Forest t*_rf = {t_rf:.2f}"
)