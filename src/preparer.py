from pathlib import Path
import pandas as pd
from src.pipeline import nettoyer

Path("data/clean").mkdir(parents=True, exist_ok=True)
nettoyer(pd.read_csv("data/raw/clients.csv")).to_csv("data/clean/clients_clean.csv", index=False)
