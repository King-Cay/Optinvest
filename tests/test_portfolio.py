import datetime as dt
import numpy as np
import polars as pl
import pytest

from indicators_computing import compute_portfolio_volatility


def _make_df(dates: list[dt.date], closes: list[float]) -> pl.DataFrame:
    """Helper pour construire rapidement un DataFrame Polars de test."""
    return pl.DataFrame({"Date": dates, "Close": closes})


def test_constant_prices_zero_volatility():
    """Des prix constants doivent donner une volatilité strictement nulle."""
    dates = [dt.date(2025, 1, d) for d in range(1, 6)]
    df_a = _make_df(dates, [100.0, 100.0, 100.0, 100.0, 100.0])
    df_b = _make_df(dates, [50.0, 50.0, 50.0, 50.0, 50.0])

    vol = compute_portfolio_volatility(
        df_all={"A": df_a, "B": df_b},
        weight_dict={"A": 0.6, "B": 0.4},
        start="2025-01-01",
        finish="2025-01-05",
    )
    assert vol == pytest.approx(0.0, abs=1e-12)


def test_perfect_negative_correlation_hedges_to_zero():
    """
    Test mathématique clé : deux actifs aux log-rendements exactement opposés (+r / -r)
    avec des poids 50/50 doivent s'annuler (volatilité = 0).
    Si la matrice de covariance est mal calculée, ce test échoue.
    """
    dates = [dt.date(2025, 1, d) for d in range(1, 6)]
    # Log-rendements de A : +0.1, -0.1, +0.1, -0.1
    # Log-rendements de B : -0.1, +0.1, -0.1, +0.1
    r = 0.1
    closes_a = [100.0, 100.0 * np.exp(r), 100.0, 100.0 * np.exp(r), 100.0]
    closes_b = [100.0, 100.0 * np.exp(-r), 100.0, 100.0 * np.exp(-r), 100.0]

    vol = compute_portfolio_volatility(
        df_all={"A": _make_df(dates, closes_a), "B": _make_df(dates, closes_b)},
        weight_dict={"A": 0.5, "B": 0.5},
        start=dates[0],
        finish=dates[-1],
    )
    assert vol == pytest.approx(0.0, abs=1e-12)


def test_single_asset_matches_manual_std():
    """Avec un poids de 100 % sur A, la volatilité doit égaler l'écart-type échantillonnal (ddof=1) de A."""
    dates = [dt.date(2025, 1, d) for d in range(1, 6)]
    closes_a = [100.0, 110.0, 105.0, 115.0, 120.0]
    closes_b = [50.0, 48.0, 52.0, 49.0, 51.0]

    expected_log_returns = np.log(np.array(closes_a[1:]) / np.array(closes_a[:-1]))
    expected_vol = float(np.std(expected_log_returns, ddof=1))

    vol = compute_portfolio_volatility(
        df_all={"A": _make_df(dates, closes_a), "B": _make_df(dates, closes_b)},
        weight_dict={"A": 1.0, "B": 0.0},
        start=dates[0],
        finish=dates[-1],
    )
    assert vol == pytest.approx(expected_vol, rel=1e-9)


def test_annualization_scaling():
    """Vérifie que annualize=True multiplie exactement la volatilité journalière par sqrt(252)."""
    dates = [dt.date(2025, 1, d) for d in range(1, 6)]
    df_a = _make_df(dates, [100.0, 102.0, 101.0, 105.0, 104.0])
    df_b = _make_df(dates, [200.0, 198.0, 202.0, 204.0, 203.0])

    daily = compute_portfolio_volatility(
        {"A": df_a, "B": df_b}, {"A": 0.5, "B": 0.5}, dates[0], dates[-1], annualize=False
    )
    annual = compute_portfolio_volatility(
        {"A": df_a, "B": df_b}, {"A": 0.5, "B": 0.5}, dates[0], dates[-1], annualize=True
    )
    assert annual == pytest.approx(daily * np.sqrt(252), rel=1e-9)


def test_inner_join_handles_missing_trading_days():
    """Vérifie que des jours fériés différents entre actifs sont filtrés sans crasher."""
    dates_a = [dt.date(2025, 1, 1), dt.date(2025, 1, 2), dt.date(2025, 1, 3), dt.date(2025, 1, 4)]
    # B n'a pas coté le 2 janvier, mais a coté le 5 janvier
    dates_b = [dt.date(2025, 1, 1), dt.date(2025, 1, 3), dt.date(2025, 1, 4), dt.date(2025, 1, 5)]

    df_a = _make_df(dates_a, [100.0, 102.0, 104.0, 103.0])
    df_b = _make_df(dates_b, [50.0, 51.0, 52.0, 53.0])

    vol = compute_portfolio_volatility(
        {"A": df_a, "B": df_b}, {"A": 0.5, "B": 0.5}, "2025-01-01", "2025-01-05"
    )
    assert vol >= 0.0 and not np.isnan(vol)


def test_raises_on_insufficient_common_dates():
    """Doit lever une ValueError s'il y a moins de 2 rendements communs."""
    df_a = _make_df([dt.date(2025, 1, 1), dt.date(2025, 1, 2), dt.date(2025, 1, 3)], [100.0, 101.0, 102.0])
    df_b = _make_df([dt.date(2025, 1, 3), dt.date(2025, 1, 4), dt.date(2025, 1, 5)], [50.0, 51.0, 52.0])

    with pytest.raises(ValueError, match="Pas assez de dates communes"):
        compute_portfolio_volatility(
            {"A": df_a, "B": df_b}, {"A": 0.5, "B": 0.5}, "2025-01-01", "2025-01-05"
        )


def test_raises_on_inverted_dates():
    """Doit lever une ValueError si start > finish."""
    dates = [dt.date(2025, 1, d) for d in range(1, 5)]
    df_a = _make_df(dates, [100.0, 101.0, 102.0, 103.0])

    with pytest.raises(ValueError, match="antérieur ou égal"):
        compute_portfolio_volatility(
            {"A": df_a}, {"A": 1.0}, "2025-01-10", "2025-01-01"
        )