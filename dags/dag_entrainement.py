from datetime import datetime, timedelta
from pathlib import Path
from airflow.sdk import dag, task

BASE = Path(__file__).resolve().parents[1]
CLEAN = str(BASE / "data/clean/clients_clean.csv")
SEUIL = 0.75
CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
)
def mlops_entrainement():
    @task
    def verifier_donnees():
        import pandas as pd
        from src.schema import schema
        schema.validate(pd.read_csv(CLEAN), lazy=True)
        return CLEAN

    @task
    def entrainer_modele(chemin, config):
        from src.train import entrainer
        return entrainer(chemin, **config)

    @task
    def porte_qualite(aucs):
        meilleure = max(aucs)
        if meilleure < SEUIL:
            raise ValueError(f"Meilleure AUC {meilleure:.3f} < {SEUIL} : promotion bloquée")
        return meilleure

    @task
    def promouvoir(meilleure_auc):
        from src.promote import promouvoir_meilleur
        return str(promouvoir_meilleur())

    @task
    def exporter():
        from src.promote import exporter_champion
        exporter_champion()

    chemin = verifier_donnees()
    aucs = entrainer_modele.partial(chemin=chemin).expand(config=CONFIGS)
    promouvoir(porte_qualite(aucs)) >> exporter()


mlops_entrainement()
