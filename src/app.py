from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import joblib, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.joblib"
MODEL_VERSION = "1.0"
state = {}

@asynccontextmanager
async def lifespan(app):
    state["model"] = joblib.load(MODEL_PATH)
    yield

app = FastAPI(title="Churn API", lifespan=lifespan)

class Client(BaseModel):
    anciennete_mois: int = Field(ge=0, le=120)
    charges_mensuelles: float = Field(ge=0, le=1000)
    data_go_mois: float = Field(ge=0, le=200)
    nb_appels_service_client: int = Field(ge=0, le=20)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Oriental", "Centre", "Sud", "Nord"]

class Prediction(BaseModel):
    probabilite: float
    classe: int
    version_modele: str

@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}

@app.post("/predict", response_model=Prediction)
def predict(c: Client):
    p = float(state["model"].predict_proba(pd.DataFrame([c.model_dump()]))[0, 1])
    return Prediction(probabilite=p, classe=int(p >= 0.5), version_modele=MODEL_VERSION)

@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(clients: list[Client]):
    df = pd.DataFrame([c.model_dump() for c in clients])
    probas = state["model"].predict_proba(df)[:, 1]
    return [Prediction(probabilite=float(p), classe=int(p >= 0.5),
                       version_modele=MODEL_VERSION) for p in probas]
