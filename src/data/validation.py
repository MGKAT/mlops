import pandas as pd
import sys


def validate_data(input_path):
    data = pd.read_csv(input_path)

    taux_de_null = data.isnull().mean() * 100

    if (taux_de_null > 5).any():
        raise ValueError(
            "Le taux de valeurs nulles dépasse 5% pour au moins une colonne."
        )


if __name__ == "__main__":
    try:
        validate_data("data/raw/creditcard.csv")
        print("Validation des données terminée avec succès.")
    except ValueError as e:
        print(f"Erreur de validation : {e}")
        sys.exit(1)
