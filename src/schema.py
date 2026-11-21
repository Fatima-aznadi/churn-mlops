import pandera.pandas as pa

schema = pa.DataFrameSchema({
    "client_id": pa.Column(str, unique=True),
    "anciennete_mois": pa.Column(int, pa.Check.ge(0)),
    "contrat": pa.Column(str, pa.Check.isin(["Mensuel", "Annuel", "Biennal"])),
    "forfait": pa.Column(str, pa.Check.isin(["Prepaye", "Postpaye", "Pro"])),
    "region": pa.Column(str, pa.Check.isin(["Nord", "Centre", "Sud", "Oriental"])),
    "charges_mensuelles": pa.Column(float, pa.Check.gt(0), nullable=False),
    "data_go_mois": pa.Column(float, pa.Check.ge(0), nullable=False),
    "nb_appels_service_client": pa.Column(int, pa.Check.ge(0)),
    "churn": pa.Column(int, pa.Check.isin([0, 1])),
}, strict=True)
