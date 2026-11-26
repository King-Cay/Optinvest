import datetime as dt
import numpy as np
import polars as pl

def _parse_dates(start: str | dt.date, finish: str | dt.date) -> tuple[dt.date, dt.date]:
    start_date = dt.date.fromisoformat(start) if isinstance(start, str) else start
    finish_date = dt.date.fromisoformat(finish) if isinstance(finish, str) else finish
    if start_date > finish_date:
        raise ValueError("start doit être antérieur ou égal à finish.")
    return start_date, finish_date

def compute_daily_log_returns(
    asset_df: pl.DataFrame,
    start: str | dt.date,
    finish: str | dt.date,
    col_name: str = "log_return",
) -> pl.DataFrame:
    """
    Retourne le rendement logarithmique total d'un actif sur une période donnée.
    Prend automatiquement les jours de bourse les plus proches si start ou finish
    tombent un week-end ou un jour férié.

    Paramètres
    ----------
    asset_df : pl.DataFrame
        DataFrame contenant les données OHLCV (avec une colonne "Date" de type pl.Date)
    start : str
        Date de début au format "AAAA-MM-JJ"
    finish : str
        Date de fin au format "AAAA-MM-JJ"
    """

    start_date, finish_date = _parse_dates(start, finish)

    df = (
        asset_df
        .filter(pl.col("Date").is_between(start_date, finish_date))
        .sort("Date")
        .select(
            "Date",
            (pl.col("Close") / pl.col("Close").shift(1)).log().alias(col_name),
        )
        .drop_nulls()
    )

    if df.height < 2:
        raise ValueError("Pas assez de jours de cotation sur la période sélectionnée.")
    return df


def compute_portfolio_volatility(
    df_all: dict[str, pl.DataFrame],
    weight_dict: dict[str, float],
    start: str | dt.date,
    finish: str | dt.date,
    annualize: bool = False,
) -> float:
    """Calcule la volatilité (écart-type) du portefeuille sur la période donnée."""
    companies = list(df_all.keys())

    # 1. Calcul vectorisé des rendements journaliers pour chaque actif
    returns_dfs = [
        compute_daily_log_returns(df_all[c], start, finish, col_name=c)
        for c in companies
    ]

    # 2. Alignement strict des dates (inner join)
    aligned = returns_dfs[0]
    for df in returns_dfs[1:]:
        aligned = aligned.join(df, on="Date", how="inner")

    if aligned.height < 2:
        raise ValueError("Pas assez de dates communes entre les actifs.")
    print(aligned.height)
    print(aligned)

    # 3. Matrice de covariance (ddof=1 par défaut dans np.cov) et calcul sqrt(w^T * Cov * w)
    returns_matrix = aligned.select(companies).to_numpy()
    cov_matrix = np.cov(returns_matrix, rowvar=False, ddof=1)
    weights = np.array([weight_dict[c] for c in companies], dtype=float)

    daily_vol = float(np.sqrt(weights.T @ cov_matrix @ weights))
    return daily_vol * np.sqrt(252) if annualize else daily_vol