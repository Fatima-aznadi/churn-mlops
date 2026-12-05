import pytest
from fastapi.testclient import TestClient
from src.app import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

OK = {"anciennete_mois": 2, "charges_mensuelles": 80, "data_go_mois": 5,
      "nb_appels_service_client": 5, "contrat": "Mensuel",
      "forfait": "Prepaye", "region": "Oriental"}

def test_health(client):
    assert client.get("/health").status_code == 200

def test_proba_dans_0_1(client):
    r = client.post("/predict", json=OK)
    assert r.status_code == 200
    assert 0 <= r.json()["probabilite"] <= 1

def test_client_a_risque(client):
    assert client.post("/predict", json=OK).json()["classe"] == 1

def test_contrat_inconnu_422(client):
    assert client.post("/predict", json={**OK, "contrat": "Inconnu"}).status_code == 422

def test_batch(client):
    r = client.post("/predict_batch", json=[OK, OK])
    assert r.status_code == 200 and len(r.json()) == 2
