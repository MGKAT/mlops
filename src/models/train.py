import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
import pandas as pd
import os
import yaml

# Lecture du fichier de configuration
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Récupération de l'adresse du serveur via la variable d'environnement

mlflow_uri = os.getenv("MLFLOW_TRACKING_URI")
if mlflow_uri:
    mlflow.set_tracking_uri(mlflow_uri)
    print(f"Connexion au serveur MLflow : {mlflow_uri}")
else:
    # Mode local si lancé sur Windows sans Docker
    mlflow.set_tracking_uri("./mlruns")
    print("Mode local : écriture dans ./mlruns")

# Configuration de MLflow
mlflow.set_experiment("Detection_Fraude_Credit")

# Chargement des données d'entraînement
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv")

# Chargement des données de test
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")

# --- RUN 1 : LOGISTIC REGRESSION ---
lr_cfg = config["models"]["logistic_regression"]
with mlflow.start_run(run_name="Logistic_Regression_Baseline"):
    rgs = LogisticRegression(
        max_iter=lr_cfg["max_iter"],
        random_state=lr_cfg["random_state"],
        class_weight=lr_cfg["class_weight"],
    )
    rgs.fit(X_train, y_train.values.ravel())
    y_pred = rgs.predict_proba(X_test)[:, 1]
    score_auprc = average_precision_score(y_test, y_pred)

    # Logging
    mlflow.log_params(lr_cfg)
    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_metric("auprc", score_auprc)
    mlflow.sklearn.log_model(rgs, "model_baseline")

# --- RUN 2 : RANDOM FOREST ---
rf_cfg = config["models"]["random_forest"]
with mlflow.start_run(run_name="Random_Forest_Baseline"):
    clf = RandomForestClassifier(
        n_estimators=rf_cfg["n_estimators"],
        max_depth=rf_cfg["max_depth"],
        random_state=rf_cfg["random_state"],
        class_weight=rf_cfg["class_weight"],
    )
    clf.fit(X_train, y_train.values.ravel())
    y_pred_rf = clf.predict_proba(X_test)[:, 1]
    score_auprc_rf = average_precision_score(y_test, y_pred_rf)

    # Logging des paramètres et métriques
    mlflow.log_params(rf_cfg)
    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_metric("auprc", score_auprc_rf)
    mlflow.sklearn.log_model(clf, "model_random_forest")

# --- RUN 3 : XGBoost ---

xgb_cfg = config["models"]["xgboost"]
with mlflow.start_run(run_name="XGBoost_Baseline"):
    xgb_clf = XGBClassifier(
        n_estimators=xgb_cfg["n_estimators"],
        max_depth=xgb_cfg["max_depth"],
        random_state=xgb_cfg["random_state"],
        scale_pos_weight=xgb_cfg["scale_pos_weight"],
    )
    xgb_clf.fit(X_train, y_train.values.ravel())
    y_pred_xgb = xgb_clf.predict_proba(X_test)[:, 1]
    score_auprc_xgb = average_precision_score(y_test, y_pred_xgb)

    # Logging
    mlflow.log_params(xgb_cfg)
    mlflow.log_param("model_type", "XGBClassifier")
    mlflow.log_metric("auprc", score_auprc_xgb)
    mlflow.sklearn.log_model(xgb_clf, "model_xgboost")

print("Entraînement terminé et configuré via YAML.")
