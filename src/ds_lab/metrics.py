"""Evaluation metrics and clustering helpers for DS_LAB."""

from typing import Any

import numpy as np


def evaluate_classifier(
    observed: Any,
    predicted: Any,
    positive_probability: Any,
) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    return {
        "Précision": float(precision_score(observed, predicted, zero_division=0)),
        "Rappel": float(recall_score(observed, predicted, zero_division=0)),
        "F1": float(f1_score(observed, predicted, zero_division=0)),
        "Average Precision": float(average_precision_score(observed, positive_probability)),
        "ROC AUC": float(roc_auc_score(observed, positive_probability)),
    }


def evaluate_regressor(observed: Any, predicted: Any) -> dict[str, float]:
    """Compute standard regression metrics."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    return {
        "MAE": float(mean_absolute_error(observed, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(observed, predicted))),
        "R²": float(r2_score(observed, predicted)),
    }


def evaluate_clustering(X_mat: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute internal clustering metrics excluding DBSCAN noise (-1)."""
    from sklearn.metrics import (
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )

    arr_labels = np.asarray(labels)
    n_clusters = len(set(arr_labels) - {-1})
    noise_pct = float((arr_labels == -1).mean() * 100)
    mask = arr_labels != -1
    if not 2 <= n_clusters < mask.sum():
        return {
            "Clusters": float(n_clusters),
            "Bruit (%)": round(noise_pct, 2),
            "Silhouette (↑)": float("nan"),
            "Davies-Bouldin (↓)": float("nan"),
            "Calinski-Harabasz (↑)": float("nan"),
        }
    return {
        "Clusters": float(n_clusters),
        "Bruit (%)": round(noise_pct, 2),
        "Silhouette (↑)": round(float(silhouette_score(X_mat[mask], arr_labels[mask])), 3),
        "Davies-Bouldin (↓)": round(float(davies_bouldin_score(X_mat[mask], arr_labels[mask])), 3),
        "Calinski-Harabasz (↑)": round(float(calinski_harabasz_score(X_mat[mask], arr_labels[mask])), 1),
    }


def kmeans_from_scratch(
    X_arr: np.ndarray,
    k: int,
    max_iter: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Run Lloyd's K-means algorithm from scratch using a seeded Generator."""
    if k < 1 or k > len(X_arr):
        raise ValueError(f"k={k} must be between 1 and len(X_arr)={len(X_arr)}.")
    if max_iter < 1:
        raise ValueError("max_iter must be positive.")
    rng = np.random.default_rng(seed)
    idx_init = rng.choice(len(X_arr), size=k, replace=False)
    centroids = X_arr[idx_init].copy()
    inertias_hist: list[float] = []
    labels = np.zeros(len(X_arr), dtype=int)
    for _ in range(max_iter):
        dists = np.linalg.norm(X_arr[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        inertias_hist.append(float(np.sum((X_arr - centroids[labels]) ** 2)))
        new_c = np.array([
            X_arr[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
            for j in range(k)
        ])
        if np.allclose(centroids, new_c):
            break
        centroids = new_c
    labels = np.argmin(np.linalg.norm(X_arr[:, None, :] - centroids[None, :, :], axis=2), axis=1)
    return labels, centroids, inertias_hist
