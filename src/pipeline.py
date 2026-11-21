import numpy as np
import pandas as pd

def nettoyer(df):
    df = df.drop_duplicates(subset="client_id").copy()
    df.loc[df["data_go_mois"] < 0, "data_go_mois"] = np.nan
    for c in ["charges_mensuelles", "data_go_mois"]:
        df[c] = df[c].fillna(df[c].median())
    return df.reset_index(drop=True)

