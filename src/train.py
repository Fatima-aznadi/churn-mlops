from pathlib import Path
import mlflow, mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parents[1]
URI = f"sqlite:///{BASE / 'mlflow.db'}"
EXPERIENCE, MODEL_NAME = "churn-telecom", "churn-model"
NUM = ["anciennete_mois", "charges_mensuelles", "data_go_mois", "nb_appels_service_client"]
CAT = ["contrat", "forfait", "region"]


def entrainer(data, model="logreg", C=1.0, n_estimators=200, max_depth=None):
    mlflow.set_tracking_uri(URI)
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(EXPERIENCE, artifact_location=(BASE / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIENCE)

    df = pd.read_csv(data)
    X, y = df[NUM + CAT], df["churn"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    prep = ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
        params = {"model": "logreg", "C": C}
    else:
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                     random_state=42, n_jobs=-1)
        params = {"model": "rf", "n_estimators": n_estimators, "max_depth": max_depth}
    pipe = Pipeline([("prep", prep), ("clf", clf)])

    with mlflow.start_run():
        mlflow.log_params(params)
        pipe.fit(Xtr, ytr)
        auc = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
        pred = pipe.predict(Xte)
        mlflow.log_metrics({"auc": auc, "f1": f1_score(yte, pred),
                            "accuracy": accuracy_score(yte, pred)})
        mlflow.sklearn.log_model(pipe, name="model",
                                 signature=infer_signature(Xtr, pipe.predict(Xtr)),
                                 registered_model_name=MODEL_NAME,
                                 serialization_format="cloudpickle")
    return float(auc)


if __name__ == "__main__":
    print(entrainer(str(BASE / "data/clean/clients_clean.csv"), "logreg", C=1.0))
