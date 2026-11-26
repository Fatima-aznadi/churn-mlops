import mlflow, mlflow.sklearn
import pandas as pd
from src.train import URI, MODEL_NAME, BASE

mlflow.set_tracking_uri(URI)
modele = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
df = pd.read_csv(BASE / "data/clean/clients_clean.csv").head(3)
X = df.drop(columns=["client_id", "churn"])
for cid, p in zip(df["client_id"], modele.predict_proba(X)[:, 1]):
    print(cid, f"proba churn = {p:.3f}")
