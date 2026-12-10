import json
import pandas as pd
from src.generate_data import generate
from src.pipeline import nettoyer
from src.train import BASE, NUM, CAT

REF = BASE / "data/clean/clients_clean.csv"
LOT = BASE / "data/lots/lot_clean.csv"
REPORTS = BASE / "reports"


def collecter_lot(drift=0.0, seed=123, n=2000):
    """Génère un nouveau lot de clients (avec dérive), le nettoie et le sauvegarde."""
    LOT.parent.mkdir(parents=True, exist_ok=True)
    nettoyer(generate(n, seed, drift)).to_csv(LOT, index=False)
    return str(LOT)


def _rapport():
    try:  # Evidently récent
        from evidently import Report
        from evidently.presets import DataDriftPreset
        return Report([DataDriftPreset()]), "new"
    except ImportError:  # Evidently ancien
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
        return Report(metrics=[DataDriftPreset()]), "old"


def _chercher_part(obj):
    """Cherche la part de variables en dérive dans le résultat d'Evidently."""
    if isinstance(obj, dict):
        if "share_of_drifted_columns" in obj:
            return obj["share_of_drifted_columns"]
        if "DriftedColumnsCount" in str(obj.get("metric_name", "")) and isinstance(obj.get("value"), dict):
            return obj["value"].get("share")
        for v in obj.values():
            r = _chercher_part(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _chercher_part(v)
            if r is not None:
                return r
    return None


def analyser_derive():
    """Compare le lot aux données d'entraînement, sauvegarde reports/derive.html
    et renvoie la part de variables en dérive."""
    ref = pd.read_csv(REF)[NUM + CAT]
    cur = pd.read_csv(LOT)[NUM + CAT]
    REPORTS.mkdir(exist_ok=True)
    rapport, mode = _rapport()
    if mode == "new":
        res = rapport.run(current_data=cur, reference_data=ref)
        res.save_html(str(REPORTS / "derive.html"))
        d = res.dict()
    else:
        rapport.run(reference_data=ref, current_data=cur)
        rapport.save_html(str(REPORTS / "derive.html"))
        d = rapport.as_dict()
    part = _chercher_part(d)
    if part is None:
        raise RuntimeError("Part de dérive introuvable dans le résultat d'Evidently")
    return float(part)


# ---------- Étape 2 : performance et décision ----------
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score
from src.train import URI, MODEL_NAME

SEUIL_DERIVE = 0.30   # réentraîner si plus de 30 % des variables dérivent
SEUIL_AUC = 0.05      # ... ou si l'AUC perd plus de 0,05


def auc_champion_sur_lot():
    """AUC d'entraînement du champion vs AUC du champion sur le lot (étiquettes connues)."""
    mlflow.set_tracking_uri(URI)
    client = MlflowClient(tracking_uri=URI)
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    auc_train = client.get_run(mv.run_id).data.metrics["auc"]
    modele = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    lot = pd.read_csv(LOT)
    auc_lot = roc_auc_score(lot["churn"], modele.predict_proba(lot[NUM + CAT])[:, 1])
    return {"auc_train": float(auc_train), "auc_lot": float(auc_lot),
            "chute": float(auc_train - auc_lot)}


def decider(part_derive, perf):
    """Règle de décision ; écrit le bilan dans reports/bilan.json."""
    raisons = []
    if part_derive > SEUIL_DERIVE:
        raisons.append(f"dérive {part_derive:.0%} > {SEUIL_DERIVE:.0%}")
    if perf["chute"] > SEUIL_AUC:
        raisons.append(f"AUC en baisse de {perf['chute']:.3f} > {SEUIL_AUC}")
    bilan = {"part_derive": float(part_derive), **perf,
             "reentrainer": bool(raisons), "raisons": raisons}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "bilan.json").write_text(json.dumps(bilan, indent=2, ensure_ascii=False))
    return bilan


# ---------- Étape 3 : réentraînement prudent ----------
from src.train import entrainer


def _moitiés_lot():
    """Coupe le lot en deux moitiés (mélange fixe) : 1re pour entraîner, 2e pour évaluer."""
    lot = pd.read_csv(LOT).sample(frac=1, random_state=42).reset_index(drop=True)
    m = len(lot) // 2
    return lot.iloc[:m], lot.iloc[m:]


def reentrainer():
    """Entraîne un challenger sur anciennes données + 1re moitié du lot.
    Renvoie le numéro de la nouvelle version dans le registre."""
    premiere, _ = _moitiés_lot()
    combine = pd.concat([pd.read_csv(REF), premiere], ignore_index=True)
    chemin = BASE / "data/lots/train_combine.csv"
    combine.to_csv(chemin, index=False)
    entrainer(str(chemin), model="logreg", C=1.0)
    client = MlflowClient(tracking_uri=URI)
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    return max(int(v.version) for v in versions)


def comparer_et_promouvoir(version):
    """Évalue champion et challenger sur la 2e moitié du lot (jamais vue à l'entraînement).
    Déplace l'alias champion seulement si le challenger fait strictement mieux."""
    _, test = _moitiés_lot()
    X, y = test[NUM + CAT], test["churn"]
    mlflow.set_tracking_uri(URI)
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    challenger = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    auc_champion = float(roc_auc_score(y, champion.predict_proba(X)[:, 1]))
    auc_challenger = float(roc_auc_score(y, challenger.predict_proba(X)[:, 1]))
    promu = auc_challenger > auc_champion
    if promu:
        MlflowClient(tracking_uri=URI).set_registered_model_alias(MODEL_NAME, "champion", str(version))
    res = {"version_challenger": int(version), "auc_champion": auc_champion,
           "auc_challenger": auc_challenger, "promu": promu}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "comparaison.json").write_text(json.dumps(res, indent=2))
    return res


# ---------- Bonus : alerte ----------
def ecrire_alerte():
    """Écrit une ligne dans reports/alertes.log quand le DAG décide de réentraîner."""
    from datetime import datetime
    bilan = json.loads((REPORTS / "bilan.json").read_text())
    ligne = (f"{datetime.now():%Y-%m-%d %H:%M:%S} ALERTE : réentraînement déclenché "
             f"({', '.join(bilan['raisons'])})\n")
    with open(REPORTS / "alertes.log", "a", encoding="utf-8") as f:
        f.write(ligne)
    return ligne
