import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from airflow.sdk import dag, task
from src.pipeline import nettoyer
from src.schema import schema

BASE = Path(__file__).resolve().parents[1]

@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
)
def dataops_preparation():
    @task
    def extraire():
        return str(BASE / "data/raw/clients.csv")

    @task
    def nettoyer_donnees(chemin):
        out = BASE / "data/clean/clients_clean.csv"
        nettoyer(pd.read_csv(chemin)).to_csv(out, index=False)
        return str(out)

    @task
    def valider_donnees(chemin):
        schema.validate(pd.read_csv(chemin), lazy=True)
        return chemin

    @task
    def publier(chemin):
        dest = BASE / "data/published/clients.csv"
        shutil.copy(chemin, dest)
        print(f"Publié : {dest}")

    publier(valider_donnees(nettoyer_donnees(extraire())))

dataops_preparation()
