"""Functions to visualise the performance of machine learning models."""

from collections import defaultdict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def confusion_matricies(classification_predictions: dict) -> None:
    """Plot confusion matricies for classification models."""
    unpacked_classification_predictions = defaultdict(list)

    for _, predictions in classification_predictions.items():
        unpacked_classification_predictions["true"].extend(predictions["true"])
        unpacked_classification_predictions["rf"].extend(predictions["rf"])
        unpacked_classification_predictions["chemprop_rf"].extend(
            predictions["chemprop_rf"]
        )
        unpacked_classification_predictions["chemprop"].extend(predictions["chemprop"])

    _, ax = plt.subplots(1, 3, figsize=(18, 6))
    for i, (name, preds) in enumerate(
        [
            ("Random Forest", unpacked_classification_predictions["rf"]),
            ("Chemprop-RF", unpacked_classification_predictions["chemprop_rf"]),
            ("Chemprop", unpacked_classification_predictions["chemprop"]),
        ]
    ):
        sns.heatmap(
            pd.crosstab(
                unpacked_classification_predictions["true"],
                preds,
                rownames=["Actual"],
                colnames=["Predicted"],
            ),
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax[i],
        )
        ax[i].collections[0].colorbar.remove()
        ax[i].set_title(name)


def scatter_plots(regression_predictions: dict) -> None:
    """Plot scatter plots for regression models."""
    unpacked_regression_predictions = defaultdict(list)

    for _, predictions in regression_predictions.items():
        unpacked_regression_predictions["true"].extend(predictions["true"])
        unpacked_regression_predictions["rf"].extend(predictions["rf"])
        unpacked_regression_predictions["chemprop_rf"].extend(
            predictions["chemprop_rf"]
        )
        unpacked_regression_predictions["chemprop"].extend(predictions["chemprop"])

    _, ax = plt.subplots(1, 3, figsize=(18, 6))
    for i, (name, preds) in enumerate(
        [
            ("Random Forest", unpacked_regression_predictions["rf"]),
            ("Chemprop-RF", unpacked_regression_predictions["chemprop_rf"]),
            ("Chemprop", unpacked_regression_predictions["chemprop"]),
        ]
    ):
        x_min, x_max = (
            min(unpacked_regression_predictions["true"]) * 1.05,
            max(unpacked_regression_predictions["true"]) * 1.05,
        )
        ax[i].plot([x_min, x_max], [x_min, x_max], "k--", lw=2)
        sns.scatterplot(
            x=unpacked_regression_predictions["true"], y=preds, ax=ax[i], size=1
        )
        ax[i].set(
            title=name,
            xlabel="True (logS)",
            ylabel="Predicted (logS)",
            xlim=(x_min, x_max),
            ylim=(x_min, x_max),
        )
        ax[i].legend_.remove()
        ax[i].text(
            0.05,
            0.85,
            f"R² = {r2_score(unpacked_regression_predictions["true"], preds):.2f}"
            + f"\nRMSE = {root_mean_squared_error(unpacked_regression_predictions["true"], preds):.2f}"
            + f"\nMAE = {mean_absolute_error(unpacked_regression_predictions["true"], preds):.2f}",
            transform=ax[i].transAxes,
        )
