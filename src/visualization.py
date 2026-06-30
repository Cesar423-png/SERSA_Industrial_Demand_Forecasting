"""
visualization.py
================
Reusable plot utilities for:
SERSA Industrial Demand Forecasting

Author: Cesar Enrique Banda Martinez
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Color constants
# ---------------------------------------------------------------------------
COLOR_ACTUAL      = "#2C7BB6"
COLOR_NAIVE       = "#AAAAAA"
COLOR_SEASONAL    = "#888888"
COLOR_PROPHET_UV  = "#1A9641"
COLOR_PROPHET_EXP = "#D7191C"
COLOR_PROPHET_IDI = "#FDAE61"
COLOR_SPLIT_LINE  = "gray"


def _format_units(ax):
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}")
    )


def plot_dataset_overview(train, test, test_start, output_path=None, figsize=(14, 10)):
    """
    Three-panel overview of all series with train/test split line.

    Parameters
    ----------
    train, test : pd.DataFrame
        Must contain Month, Units, Exports, IDI columns.
    test_start : pd.Timestamp
    output_path : str or None
    figsize : tuple
    """
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    for ax, col, color, title, ylabel in zip(
        axes,
        ["Units", "Exports", "IDI"],
        [COLOR_ACTUAL, COLOR_PROPHET_EXP, COLOR_PROPHET_UV],
        ["Monthly Transactions (Units)", "Automotive Exports (MUSD)", "Industrial Demand Index [0-100]"],
        ["Transactions", "MUSD", "IDI"]
    ):
        ax.plot(train["Month"], train[col], color=color, linewidth=2, label="Train")
        ax.plot(test["Month"],  test[col],  color=color, linewidth=2, linestyle="--", alpha=0.7, label="Test")
        ax.axvline(x=test_start, color=COLOR_SPLIT_LINE, linewidth=1.2, linestyle=":", label="Split")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.3)
        sns.despine(ax=ax)

    axes[-1].set_xlabel("Month", fontsize=10)
    fig.suptitle("Forecasting Dataset — Train vs Test Split", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.show()


def plot_forecast(train, test, forecast_df, model_name, mape_val,
                  color=COLOR_PROPHET_EXP, output_path=None, figsize=(14, 5)):
    """
    Single model forecast plot with confidence interval.

    Parameters
    ----------
    train, test : pd.DataFrame
        Must contain Month and Units.
    forecast_df : pd.DataFrame
        Must contain ds, yhat, yhat_lower, yhat_upper.
    model_name : str
    mape_val : float
    color : str
    output_path : str or None
    figsize : tuple
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(train["Month"], train["Units"],
            color=COLOR_ACTUAL, linewidth=2, label="Train (actual)")
    ax.plot(test["Month"], test["Units"],
            color=COLOR_ACTUAL, linewidth=2, linestyle="--", label="Test (actual)")
    ax.plot(forecast_df["ds"], forecast_df["yhat"],
            color=color, linewidth=2,
            label=f"{model_name} (MAPE={mape_val:.1f}%)")
    ax.fill_between(
        forecast_df["ds"],
        forecast_df["yhat_lower"],
        forecast_df["yhat_upper"],
        color=color, alpha=0.15, label="80% confidence interval"
    )
    ax.axvline(x=test["Month"].iloc[0], color=COLOR_SPLIT_LINE,
               linewidth=1.2, linestyle=":", label="Train/Test split")

    ax.set_title(f"{model_name} — Actual vs Forecast", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("Units (transactions)", fontsize=11)
    _format_units(ax)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    sns.despine()
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.show()


def plot_model_comparison_bars(comparison_df, output_path=None, figsize=(15, 5)):
    """
    Three-panel bar chart comparing MAE, RMSE, MAPE across all models.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        Must contain columns: Model, MAE, RMSE, MAPE.
    output_path : str or None
    figsize : tuple
    """
    colors = [COLOR_NAIVE, COLOR_NAIVE,
              COLOR_ACTUAL, COLOR_PROPHET_EXP, COLOR_PROPHET_IDI]

    short_labels = ["Naive", "Seas.\nNaive", "Prophet\nUniv.",
                    "Prophet\n+Exp", "Prophet\n+Exp+IDI"]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, metric in zip(axes, ["MAE", "RMSE", "MAPE"]):
        bars = ax.bar(short_labels, comparison_df[metric], color=colors, alpha=0.85)
        best_idx = comparison_df[metric].idxmin()
        bars[best_idx].set_edgecolor("black")
        bars[best_idx].set_linewidth(2)

        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_ylabel("Units" if metric != "MAPE" else "%", fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        sns.despine(ax=ax)

        for bar, val in zip(bars, comparison_df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + comparison_df[metric].max() * 0.01,
                    f"{val:,.1f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Model Comparison — MAE, RMSE, MAPE", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.show()


def plot_error_analysis(error_df, model_name, output_path=None, figsize=(14, 5)):
    """
    Two-panel error analysis: APE by month + actual vs forecast scatter.

    Parameters
    ----------
    error_df : pd.DataFrame
        Output of evaluation.error_detail().
    model_name : str
    output_path : str or None
    figsize : tuple
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].bar(error_df["Month"], error_df["APE"],
                color=COLOR_PROPHET_EXP, alpha=0.8)
    axes[0].axhline(y=error_df["APE"].mean(), color="black", linewidth=1.2,
                    linestyle="--", label=f"Mean APE = {error_df['APE'].mean():.1f}%")
    axes[0].set_title(f"APE by Month\n{model_name}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Month", fontsize=10)
    axes[0].set_ylabel("APE (%)", fontsize=10)
    axes[0].legend(fontsize=9)
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(axis="y", alpha=0.3)
    sns.despine(ax=axes[0])

    min_val = min(error_df["Actual"].min(), error_df["Forecast"].min()) * 0.95
    max_val = max(error_df["Actual"].max(), error_df["Forecast"].max()) * 1.05
    axes[1].scatter(error_df["Actual"], error_df["Forecast"],
                    color=COLOR_PROPHET_EXP, alpha=0.8, s=60)
    axes[1].plot([min_val, max_val], [min_val, max_val],
                 color="gray", linewidth=1, linestyle="--", label="Perfect forecast")
    axes[1].set_title(f"Actual vs Forecast\n{model_name}", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Actual (units)", fontsize=10)
    axes[1].set_ylabel("Forecast (units)", fontsize=10)
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)
    sns.despine(ax=axes[1])

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.show()
