# Image de base Python 3.13
FROM python:3.13-slim

# Dossier de travail dans le conteneur
WORKDIR /app

# Copie de la liste des packages à installer 
COPY requirements.txt .

# Installation des packages contenus dans requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copie de tout le code source dans le conteneur
COPY config.yaml .
COPY src/ ./src/
COPY mlruns/ ./mlruns/
COPY data/processed/scaler.joblib ./data/processed/
COPY data/processed/X_test.csv ./data/processed/ 


# Commade de lancement du script de prédiction
CMD ["python", "src/models/predict.py"]