import joblib, mlflow, mlflow.sklearn
from mlflow import MlflowClient
from src.train import URI, MODEL_NAME, BASE


def promouvoir_meilleur():
    client = MlflowClient(tracking_uri=URI)
    best = None
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        auc = client.get_run(mv.run_id).data.metrics["auc"]
        if best is None or auc > best[1]:
            best = (mv.version, auc)
    client.set_registered_model_alias(MODEL_NAME, "champion", best[0])
    return best


def exporter_champion():
    mlflow.set_tracking_uri(URI)
    client = MlflowClient(tracking_uri=URI)
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    modele = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    (BASE / "model").mkdir(exist_ok=True)
    joblib.dump(modele, BASE / "model/model.joblib")
    (BASE / "model/version.txt").write_text(str(mv.version))
