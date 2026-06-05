# ==========================================
# Import Library
# ==========================================
import os
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from imblearn.over_sampling import SMOTE
if os.getenv("GITHUB_ACTIONS") != "true": 
    mlflow.set_tracking_uri( "http://127.0.0.1:5000" )

# ==========================================
# Load Dataset
# ==========================================

X_train = pd.read_csv(
    'dataset_preprocessing/X_train.csv'
)

X_test = pd.read_csv(
    'dataset_preprocessing/X_test.csv'
)

y_train = pd.read_csv(
    'dataset_preprocessing/y_train.csv'
)

y_test = pd.read_csv(
    'dataset_preprocessing/y_test.csv'
)

print("Dataset preprocessing berhasil dimuat")


# ==========================================
# Cek Distribusi Class Sebelum SMOTE
# ==========================================

print("\nDistribusi class sebelum SMOTE:")
print(y_train.value_counts())


# ==========================================
# SMOTE
# ==========================================

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train.values.ravel()
)

print("\nSMOTE berhasil dilakukan")


# ==========================================
# Cek Distribusi Class Setelah SMOTE
# ==========================================

print("\nDistribusi class setelah SMOTE:")
print(pd.Series(y_train_smote).value_counts())


# ==========================================
# MLflow Experiment
# ==========================================

mlflow.set_experiment(
    "Heart_Disease_Tuning"
)


# ==========================================
# Hyperparameter Tuning
# ==========================================

param_grid = {

    'n_estimators': [50, 100],

    'max_depth': [5, 10],

    'min_samples_split': [2, 5]
}


# ==========================================
# Start MLflow Run
# ==========================================

with mlflow.start_run():

    rf = RandomForestClassifier(
        random_state=42
    )


    # ==========================================
    # Grid Search
    # ==========================================

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        scoring='f1',
        n_jobs=-1
    )

    grid_search.fit(
        X_train_smote,
        y_train_smote
    )

    print("\nHyperparameter tuning selesai")


    # ==========================================
    # Best Model
    # ==========================================

    best_model = grid_search.best_estimator_

    print("\nBest Parameters:")
    print(grid_search.best_params_)


    # ==========================================
    # Prediction
    # ==========================================

    y_pred = best_model.predict(X_test)


    # ==========================================
    # Evaluation
    # ==========================================

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )


    # ==========================================
    # Print Evaluation
    # ==========================================

    print("\n=== Evaluation Metrics ===")

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")


    print("\n=== Classification Report ===")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


    # ==========================================
    # Log Best Parameters
    # ==========================================

    mlflow.log_param(
        "best_n_estimators",
        grid_search.best_params_['n_estimators']
    )

    mlflow.log_param(
        "best_max_depth",
        grid_search.best_params_['max_depth']
    )

    mlflow.log_param(
        "best_min_samples_split",
        grid_search.best_params_['min_samples_split']
    )


    # ==========================================
    # Log Metrics
    # ==========================================

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    mlflow.log_metric(
        "precision",
        precision
    )

    mlflow.log_metric(
        "recall",
        recall
    )

    mlflow.log_metric(
        "f1_score",
        f1
    )


    # ==========================================
    # Log Best Model
    # ==========================================

    mlflow.sklearn.log_model(
        best_model,
        "best_random_forest_model"
    )

    print("\nBest model berhasil disimpan ke MLflow")
