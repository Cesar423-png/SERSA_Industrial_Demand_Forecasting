"""
preprocessing.py
================
Data loading and preparation utilities for:
SERSA Industrial Demand Forecasting

Author: Cesar Enrique Banda Martinez
"""

import pandas as pd
import numpy as np


def load_sales_data(filepath):
    """
    Load and parse master_sales.csv.

    Parameters
    ----------
    filepath : str

    Returns
    -------
    pd.DataFrame
        With parsed datetime column.
    """
    df = pd.read_csv(filepath)
    df["Fecha de Consumo"] = pd.to_datetime(df["Fecha de Consumo"])
    return df


def aggregate_monthly_units(sales_df, date_start=None, date_end=None):
    """
    Aggregate transaction-level sales to monthly transaction counts.
    Optionally trim to complete months only.

    Parameters
    ----------
    sales_df : pd.DataFrame
        Output of load_sales_data().
    date_start : str or pd.Timestamp, optional
        First complete month to include (e.g. '2022-05-01').
    date_end : str or pd.Timestamp, optional
        Last complete month to include (e.g. '2026-04-01').

    Returns
    -------
    pd.DataFrame
        Columns: ['Month', 'Units']
    """
    monthly = (
        sales_df
        .groupby(pd.Grouper(key="Fecha de Consumo", freq="MS"))
        .size()
        .reset_index(name="Units")
        .rename(columns={"Fecha de Consumo": "Month"})
    )

    if date_start:
        monthly = monthly[monthly["Month"] >= pd.Timestamp(date_start)]
    if date_end:
        monthly = monthly[monthly["Month"] <= pd.Timestamp(date_end)]

    return monthly.reset_index(drop=True)


def load_trade_data(filepath):
    """
    Load and parse the DataMéxico automotive parts trade flow CSV.

    Parameters
    ----------
    filepath : str

    Returns
    -------
    pd.DataFrame
        Columns: ['Month', 'Exports', 'Imports'] — values in MUSD.
    """
    df = pd.read_csv(filepath)
    df["Month"] = pd.to_datetime(df["Month"], format="%Y-%m")
    df["Trade_Value_MUSD"] = (df["Trade Value"] / 1_000_000).round(2)

    exports = (
        df[df["Flow"] == "Exportaciones"]
        [["Month", "Trade_Value_MUSD"]]
        .rename(columns={"Trade_Value_MUSD": "Exports"})
        .sort_values("Month")
        .reset_index(drop=True)
    )

    imports = (
        df[df["Flow"] == "Importaciones"]
        [["Month", "Trade_Value_MUSD"]]
        .rename(columns={"Trade_Value_MUSD": "Imports"})
        .sort_values("Month")
        .reset_index(drop=True)
    )

    return exports.merge(imports, on="Month", how="inner")


def load_idi(filepath):
    """
    Load the Industrial Demand Index from project 3.

    Parameters
    ----------
    filepath : str
        Path to 05_industrial_demand_index.csv.

    Returns
    -------
    pd.DataFrame
        Columns: ['Month', 'IDI']
    """
    df = pd.read_csv(filepath, decimal=",")
    df["Month"] = pd.to_datetime(df["Month"])
    return df[["Month", "idi_weighted"]].rename(columns={"idi_weighted": "IDI"})


def build_forecasting_dataset(monthly_units, trade_df, idi_df, lag=5,
                               train_end="2025-04-01", test_start="2025-05-01"):
    """
    Merge all data sources and build lag features and split labels.

    Parameters
    ----------
    monthly_units : pd.DataFrame
        Output of aggregate_monthly_units().
    trade_df : pd.DataFrame
        Output of load_trade_data().
    idi_df : pd.DataFrame
        Output of load_idi().
    lag : int
        Number of months to lag the external regressors. Default: 5.
    train_end : str
        Last month of training set (inclusive).
    test_start : str
        First month of test set (inclusive).

    Returns
    -------
    pd.DataFrame
        Columns: Month, Units, Exports, IDI, Exports_lag{lag}, IDI_lag{lag}, split
    """
    df = (
        monthly_units
        .merge(trade_df[["Month", "Exports"]], on="Month", how="left")
        .merge(idi_df, on="Month", how="left")
    )

    df[f"Exports_lag{lag}"] = df["Exports"].shift(lag)
    df[f"IDI_lag{lag}"]     = df["IDI"].shift(lag)

    df["split"] = df["Month"].apply(
        lambda m: "train" if m <= pd.Timestamp(train_end) else "test"
    )

    return df.reset_index(drop=True)
