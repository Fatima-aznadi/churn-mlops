import pandas as pd, pandera.pandas as pa, pytest
from src.schema import schema
from src.pipeline import nettoyer

@pytest.fixture
def brut():
    return pd.read_csv("data/raw/clients.csv")

def test_brut_viole_contrat(brut):
    with pytest.raises(pa.errors.SchemaErrors):
        schema.validate(brut, lazy=True)

def test_propre_respecte_contrat(brut):
    schema.validate(nettoyer(brut), lazy=True)

def test_taux_churn(brut):
    assert 0.10 <= nettoyer(brut)["churn"].mean() <= 0.60
