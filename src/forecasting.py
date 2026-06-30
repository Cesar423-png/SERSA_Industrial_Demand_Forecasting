"""
forecasting.py
==============
Model training and prediction utilities for:
SERSA Industrial Demand Forecasting

Author: Cesar Enrique Banda Martinez
"""

import pandas as pd
import numpy as np
from prophet import Prophet
import warnings
warnings.filterwarnings("ignore")


def naive_forecast(train_series, n_periods):
    """
    Naive forecast: repeat the last observed training value.

    Parameters
    ----------
    train_series : pd.Series
        Training target values.
    n_periods : int
        Number of periods to forecast.

    Returns
    -------
    np.ndarray
        Array of length n_periods, all equal to train_series.iloc[-1].
    """
    return np.full(n_periods, train_series.iloc[-1])


def seasonal_naive_forecast(train_df, test_df,
                              date_col="Month", target_col="Units",
                              seasonality=12):
    """
    Seasonal Naive forecast: use the same month from the previous year.

    Parameters
    ----------
    train_df : pd.DataFrame
    test_df : pd.DataFrame
    date_col : str
    target_col : str
    seasonality : int
        Number of periods in one season. Default: 12 (monthly).

    Returns
    -------
    np.ndarray
        Forecast values. NaN where no prior-year match is found.
    """
    forecasts = []
    for _, row in test_df.iterrows():
        prior_date = row[date_col] - pd.DateOffset(months=seasonality)
        match = train_df[train_df[date_col] == prior_date][target_col]
        forecasts.append(match.values[0] if len(match) > 0 else np.nan)
    return np.array(forecasts)


def fit_prophet(train_df, regressor_cols=None,
                yearly_seasonality=True,
                seasonality_mode="multiplicative"):
    """
    Fit a Prophet model with optional external regressors.

    Parameters
    ----------
    train_df : pd.DataFrame
        Prophet-format DataFrame with columns 'ds', 'y' [, regressors].
    regressor_cols : list of str or None
        Names of external regressor columns to add.
    yearly_seasonality : bool
        Default: True.
    seasonality_mode : str
        'multiplicative' or 'additive'. Default: 'multiplicative'.

    Returns
    -------
    Prophet
        Fitted model.
    """
    model = Prophet(
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode=seasonality_mode,
    )

    if regressor_cols:
        for col in regressor_cols:
            model.add_regressor(col)

    model.fit(train_df)
    return model


def prophet_predict(model, future_df):
    """
    Generate Prophet forecast and clip negative values to zero.

    Parameters
    ----------
    model : Prophet
        Fitted Prophet model.
    future_df : pd.DataFrame
        Future DataFrame from make_future_dataframe() with regressors merged.

    Returns
    -------
    pd.DataFrame
        Forecast DataFrame with yhat clipped at 0.
    """
    forecast = model.predict(future_df)
    forecast["yhat"]       = forecast["yhat"].clip(lower=0)
    forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)
    return forecast
