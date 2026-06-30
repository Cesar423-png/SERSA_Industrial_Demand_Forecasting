"""
evaluation.py
=============
Forecast evaluation utilities for:
SERSA Industrial Demand Forecasting

Author: Cesar Enrique Banda Martinez
"""

import pandas as pd
import numpy as np


def mae(y_true, y_pred):
    """Mean Absolute Error."""
    return np.mean(np.abs(np.array(y_true) - np.array(y_pred)))


def rmse(y_true, y_pred):
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))


def mape(y_true, y_pred):
    """
    Mean Absolute Percentage Error (%).

    Parameters
    ----------
    y_true, y_pred : array-like
        Actual and predicted values. y_true must be non-zero.

    Returns
    -------
    float
        MAPE as a percentage.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def evaluate(y_true, y_pred, model_name):
    """
    Compute MAE, RMSE, and MAPE for a forecast.

    Parameters
    ----------
    y_true : array-like
        Actual values.
    y_pred : array-like
        Predicted values.
    model_name : str
        Label for this model.

    Returns
    -------
    dict
        {Model, MAE, RMSE, MAPE} — all rounded.

    Examples
    --------
    >>> metrics = evaluate(test["Units"], forecast["yhat"], "Prophet + Exports")
    >>> print(metrics)
    {'Model': 'Prophet + Exports', 'MAE': 1454.3, 'RMSE': 1910.4, 'MAPE': 6.52}
    """
    return {
        "Model": model_name,
        "MAE"  : round(mae(y_true, y_pred), 1),
        "RMSE" : round(rmse(y_true, y_pred), 1),
        "MAPE" : round(mape(y_true, y_pred), 2),
    }


def error_detail(y_true, y_pred, dates, model_name=None):
    """
    Build a month-by-month error detail DataFrame.

    Parameters
    ----------
    y_true : array-like
        Actual values.
    y_pred : array-like
        Predicted values.
    dates : array-like
        Corresponding dates.
    model_name : str or None
        Optional model label column.

    Returns
    -------
    pd.DataFrame
        Columns: Month, Actual, Forecast, Error, APE, Direction
        [, Model]
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    df = pd.DataFrame({
        "Month"    : dates,
        "Actual"   : y_true,
        "Forecast" : y_pred.round(1),
        "Error"    : (y_true - y_pred).round(1),
        "APE"      : (np.abs(y_true - y_pred) / y_true * 100).round(2),
    })

    df["Direction"] = df["Error"].apply(
        lambda e: "Underforecast" if e > 0 else "Overforecast"
    )

    if model_name:
        df.insert(0, "Model", model_name)

    return df


def compare_models(metrics_list):
    """
    Build a model comparison table from a list of metric dicts.

    Parameters
    ----------
    metrics_list : list of dict
        Each dict is the output of evaluate().

    Returns
    -------
    pd.DataFrame
        Sorted by MAPE ascending.

    Examples
    --------
    >>> comparison = compare_models([naive_m, seasonal_m, prophet_m, exports_m, idi_m])
    """
    df = pd.DataFrame(metrics_list)
    return df.sort_values("MAPE").reset_index(drop=True)
