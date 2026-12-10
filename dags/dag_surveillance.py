from datetime import datetime, timedelta
from airflow.sdk import dag, task, Param


@dag(
    dag_id="mlops_surveillance",
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    params={
        "drift": Param(0.0, type="number", minimum=0, maximum=1,
                       description="Intensité de la dérive du lot simulé (0 à 1)"),
        "seed": Param(123, type="integer", description="Graine du générateur"),
    },
    default_args={"retries": 1, "retry_delay": timedelta(seconds=10)},
)
def mlops_surveillance():
    @task
    def collecter(**context):
        from src.monitor import collecter_lot
        p = context["params"]
        return collecter_lot(float(p["drift"]), int(p["seed"]))

    @task
    def derive(chemin):
        from src.monitor import analyser_derive
        return analyser_derive()

    @task
    def performance(chemin):
        from src.monitor import auc_champion_sur_lot
        return auc_champion_sur_lot()

    @task.branch
    def decider(part_derive, perf):
        from src.monitor import decider as regle
        bilan = regle(part_derive, perf)
        return "reentrainer" if bilan["reentrainer"] else "rien_a_faire"

    @task
    def reentrainer():
        from src.monitor import reentrainer as lancer
        return lancer()

    @task
    def comparer_promouvoir(version):
        from src.monitor import comparer_et_promouvoir
        return comparer_et_promouvoir(version)

    @task
    def exporter():
        from src.promote import exporter_champion
        exporter_champion()

    @task
    def rien_a_faire():
        print("Pas de dérive significative : le champion est conservé.")

    chemin = collecter()
    choix = decider(derive(chemin), performance(chemin))
    version = reentrainer()
    choix >> [version, rien_a_faire()]
    comparer_promouvoir(version) >> exporter()


mlops_surveillance()
