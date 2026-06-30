"""
feature_engineering.py
======================
Feature construction utilities for:
SERSA Industrial Demand Forecasting

Author: Cesar Enrique Banda Martinez
"""

import pandas as pd
import numpy as np


def add_lag_features(df, columns, lag, date_col="Month"):
    """
    Add lagged versions of one or more columns.

    Parameters
    ----------
    df : pd.DataFrame
        Must be sorted by date_col ascending.
    columns : list of str
        Column names to lag.
    lag : int
        Number of periods to shift forward.
    date_col : str
        Date column name. Default: 'Month'.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with added {col}_lag{lag} columns.
    """
    df = df.copy()
    for col in columns:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def add_growth_rates(df, columns):
    """
    Add month-over-month percentage change for specified columns.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list of str

    Returns
    -------
    pd.DataFrame
        With added {col}_pct columns. Inf values replaced with NaN.
    """
    df = df.copy()
    for col in columns:
        df[f"{col}_pct"] = df[col].pct_change() * 100
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def prepare_prophet_df(df, target_col="Units", date_col="Month",
                        regressor_cols=None):
    """
    Convert a standard DataFrame to Prophet input format.

    Prophet requires columns named 'ds' (datetime) and 'y' (target).
    Additional regressors are passed through as-is.

    Parameters
    ----------
    df : pd.DataFrame
    target_col : str
        Name of the target variable column. Default: 'Units'.
    date_col : str
        Name of the date column. Default: 'Month'.
    regressor_cols : list of str or None
        Additional regressor columns to include.

    Returns
    -------
    pd.DataFrame
        With columns: ds, y [, regressor_cols...]
        Rows with NaN in any column are dropped.
    """
    cols = [date_col, target_col]
    if regressor_cols:
        cols += regressor_cols

    prophet_df = df[cols].rename(columns={date_col: "ds", target_col: "y"})
    return prophet_df.dropna().reset_index(drop=True)


def build_future_with_regressors(model, periods, freq, historical_df,
                                   test_df, regressor_cols, date_col="ds"):
    """
    Build Prophet future DataFrame including regressor values for test period.

    Parameters
    ----------
    model : Prophet
        Fitted Prophet model.
    periods : int
        Number of future periods to forecast.
    freq : str
        Pandas frequency string (e.g. 'MS' for month start).
    historical_df : pd.DataFrame
        Prophet-format training DataFrame with regressors.
    test_df : pd.DataFrame
        Prophet-format test DataFrame with regressors.
    regressor_cols : list of str
        Regressor column names.
    date_col : str
        Date column name in historical and test DataFrames.

    Returns
    -------
    pd.DataFrame
        Future DataFrame with regressors merged in.
    """
    future = model.make_future_dataframe(periods=periods, freq=freq)

    all_regressors = pd.concat([
        historical_df[[date_col] + regressor_cols],
        test_df[[date_col] + regressor_cols]
    ], ignore_index=True)

    future = future.merge(all_regressors, on=date_col, how="left")
    return future
