import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def clean_data(
    input_data,
    output_path=None,
    scaler_path="data/processed/scaler.joblib",
    is_training=True,
):
    # Gestion du type d'entrée (chemin ou DataFrame)
    if isinstance(input_data, str):
        data = pd.read_csv(input_data)
    else:
        data = input_data.copy()

    # Suppression des valeurs manquantes
    data = data.dropna()

    # Traitement du Scaler
    if is_training:
        scaler = StandardScaler()
        data["Amount"] = scaler.fit_transform(data[["Amount"]])
        joblib.dump(scaler, scaler_path)
    else:
        scaler = joblib.load(scaler_path)
        data["Amount"] = scaler.transform(data[["Amount"]])

    # Sauvegarde
    if output_path:
        data.to_csv(output_path, index=False)

    return data


def split_data(
    input_path_clean, x_train_path, y_train_path, x_test_path, y_test_path
):
    data_cleaned = pd.read_csv(input_path_clean)

    # Séparation des caractéristiques (X) et de la cible (y)
    X = data_cleaned.drop("Class", axis=1)
    y = data_cleaned["Class"]

    # Division des données en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # Enregistrement des ensembles d'entraînement et de test
    X_train.to_csv(x_train_path, index=False)
    y_train.to_csv(y_train_path, index=False)
    X_test.to_csv(x_test_path, index=False)
    y_test.to_csv(y_test_path, index=False)
    print("Données divisées en ensembles d'entraînement et de test")
    print("Enregistrées dans data/processed/")


if __name__ == "__main__":
    clean_data(
        "data/raw/creditcard.csv", "data/processed/creditcard_cleaned.csv"
    )
    split_data(
        "data/processed/creditcard_cleaned.csv",
        "data/processed/X_train.csv",
        "data/processed/y_train.csv",
        "data/processed/X_test.csv",
        "data/processed/y_test.csv",
    )
