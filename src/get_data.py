import polars as pl
from pathlib import Path
from src.config import DATASET_PATH

def get_data():
    dossier_data = Path(__file__).resolve().parent.parent / DATASET_PATH
    fichiers = sorted(dossier_data.glob("*.csv"))

    df_all = {}
    for fichier in fichiers:
        name = fichier.name.split(".")[0]
        df = pl.read_csv(fichier)
        df_all[name] = df.with_columns(
            pl.col("Date").str.to_date("%Y-%m-%d")
        )
    return df_all
        
if __name__ == "__main__":
    df_all = get_data()