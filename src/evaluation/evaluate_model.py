import mlflow.sklearn
from sklearn.metrics import (
    PrecisionRecallDisplay,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import matplotlib.pyplot as plt
import pandas as pd


def evaluate_all_models():
    # Récupération des derniers runs (évite les IDs en dur)
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("Detection_Fraude_Credit")
    runs = client.search_runs(
        experiment.ids, order_by=["attributes.start_time DESC"], max_results=3
    )

    # On crée le dictionnaire nom_modele: run_id dynamiquement
    run_dict = {
        run.data.params.get("model_type", "model"): run.info.run_id for run in runs
    }

    # Chargement des données de test
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv")

    fig_pr, ax_pr = plt.subplots(figsize=(10, 8))
    fig_cm, axes_cm = plt.subplots(1, 3, figsize=(20, 5))

    # On ouvre un run global pour stocker la comparaison
    with mlflow.start_run(run_name="Evaluation_Comparative"):
        for i, (model_name, run_id) in enumerate(run_dict.items()):
            # Chargement du modèle depuis MLflow
            model_uri = f"runs:/{run_id}/{model_name}"
            model = mlflow.sklearn.load_model(model_uri)

            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)

            # Courbe PR
            PrecisionRecallDisplay.from_predictions(
                y_test, y_prob, name=model_name, ax=ax_pr
            )

            # Matrice de confusion
            cm = confusion_matrix(y_test, y_pred)
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm, display_labels=["Normal", "Fraude"]
            )
            disp.plot(ax=axes_cm[i], cmap="Blues", colorbar=False)
            axes_cm[i].set_title(f"{model_name}")

        # Finalisation de la figure PR
        ax_pr.set_title("Comparaison des Courbes Précision-Rappel")
        fig_cm.tight_layout()

        # 2. ENVOI VERS MLFLOW (C'est ce qui te donne les points !) [cite: 59, 75]
        mlflow.log_figure(fig_pr, "comparison_pr_curves.png")
        mlflow.log_figure(fig_cm, "comparison_matrices.png")

        print("Évaluation terminée. Figures envoyées sur MLflow.")


if __name__ == "__main__":

    evaluate_all_models()
