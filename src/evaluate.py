"""Shared evaluation helpers for the BNPL late-payment models.

Usage (from a notebook):
    from src.evaluate import evaluate_model, results_table

    results = [
        evaluate_model(dt, X_test, y_test, "Decision Tree"),
        evaluate_model(rf, X_test, y_test, "Random Forest"),
    ]
    results_table(results)

    plot_roc({"Decision Tree": dt, "Random Forest": rf}, X_test, y_test)
    plot_confusion(dt, X_test, y_test, "Decision Tree")

The target is imbalanced (~22% late payers), so compare models mainly on
F1 and ROC-AUC rather than accuracy.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Fixed colour order so each model keeps the same colour across ROC charts.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]
CLASS_LABELS = ["On time (0)", "Late (1)"]


def evaluate_model(model, X_test, y_test, name):
    """Score a fitted classifier on the test set.

    Args:
        model: Any fitted sklearn-style classifier with predict and predict_proba.
        X_test: Test features.
        y_test: True test labels (1 = late payment).
        name: Label for the model in the results table.

    Returns:
        dict with keys model, accuracy, precision, recall, f1, roc_auc.
        Precision, recall and F1 are for the positive class (late payment).
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def results_table(results):
    """Combine evaluate_model outputs into one comparison table.

    Args:
        results: List of dicts returned by evaluate_model.

    Returns:
        DataFrame indexed by model name, sorted by F1 (best first),
        rounded to 3 decimals.
    """
    return (
        pd.DataFrame(results)
        .set_index("model")
        .sort_values("f1", ascending=False)
        .round(3)
    )


def plot_roc(models, X_test, y_test, ax=None):
    """Plot ROC curves for one or more fitted classifiers on the same axes.

    Args:
        models: Dict of {name: fitted model}. Pass the models in the same
            order every time so each one keeps its colour (max 8).
        X_test: Test features.
        y_test: True test labels (1 = late payment).
        ax: Optional matplotlib Axes to draw on.

    Returns:
        The matplotlib Axes.
    """
    if len(models) > len(COLORS):
        raise ValueError(f"plot_roc supports at most {len(COLORS)} models")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    for (name, model), color in zip(models.items(), COLORS):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#9a9893", linewidth=1, linestyle="--",
            label="Random guess (AUC = 0.5)")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), title="ROC curve",
           xlabel="False positive rate (on-time customers flagged as late)",
           ylabel="True positive rate (late payers caught)")
    ax.grid(color="#e5e4df", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    return ax


def plot_confusion(model, X_test, y_test, name, ax=None):
    """Plot the confusion matrix of one fitted classifier.

    Each cell shows the count and its share of the true class (row %), so
    the bottom-right cell is the recall for late payers.

    Args:
        model: Fitted sklearn-style classifier.
        X_test: Test features.
        y_test: True test labels (1 = late payment).
        name: Model name for the title.
        ax: Optional matplotlib Axes to draw on.

    Returns:
        The matplotlib Axes.
    """
    cm = confusion_matrix(y_test, model.predict(X_test), labels=[0, 1])
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(cm.shape):
        dark = row_pct[i, j] > 0.5
        ax.text(j, i, f"{cm[i, j]}\n({row_pct[i, j]:.0%})", ha="center", va="center",
                fontsize=12, color="white" if dark else "#0b0b0b")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_LABELS,
           yticklabels=CLASS_LABELS, xlabel="Predicted", ylabel="Actual",
           title=f"Confusion matrix: {name}")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax
