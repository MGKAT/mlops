import os
import mlflow.sklearn
import pandas as pd


def prediction(model_folder_name):
    base_path = os.path.join("mlruns", "1", "models", model_folder_name)

    # Recherche automatique du fichier MLmodel
    actual_model_path = None
    for root, dirs, files in os.walk(base_path):
        if "MLmodel" in files:
            actual_model_path = root
            break

    if not actual_model_path:
        print(f"Impossible de trouver le fichier MLmodel dans {base_path}")
        return

    print(f"Modèle détecté dans : {actual_model_path}")

    try:
        loaded_model = mlflow.sklearn.load_model(actual_model_path)
        X_test = pd.read_csv("data/processed/X_test.csv")
        y_pred = loaded_model.predict(X_test)

        print("-" * 30)
        print("SUCCÈS DANS DOCKER")
        print(f"Fraudes détectées : {int(y_pred.sum())}")
        print(f"Total testé : {len(y_pred)}")
        print("-" * 30)

    except Exception as e:
        print(f"Erreur : {e}")


if __name__ == "__main__":

    prediction("m-9e0c4fc01ed7461ebb1d50ef985662e5")
