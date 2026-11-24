import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.manifold import MDS
from sklearn.metrics import pairwise_distances

import plotly.graph_objects as go


class KNNModel:

    def __init__(self, features, n_neighbors=5):
        self.features = features
        self.n_neighbors = n_neighbors

        self.regression_model = None
        self.similarity_model = None

        self.scaler_regression = StandardScaler()
        self.scaler_similarity = StandardScaler()

        self.df = None
        self.similarity_df = None
        self.similarity_ids = None

    # -----------------------------------------
    # 1. Regression: Numerischen Wert vorhersagen
    # -----------------------------------------

    def train_regression(self, df, target):
        self.df = df.copy()

        X = df[self.features]
        y = df[target]

        self.regression_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "knn",
                    KNeighborsRegressor(
                        n_neighbors=self.n_neighbors, weights="distance"
                    ),
                ),
            ]
        )
        self.regression_model.fit(X, y)

        return self

    def predict(self, data):
        if self.regression_model is None:
            raise ValueError("Regressionsmodell wurde noch nicht trainiert.")

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        return self.regression_model.predict(data[self.features])

    # -----------------------------------------
    # 2. Ähnlichkeitssuche: Ähnliche Datensätze
    # -----------------------------------------

    def train_similarity(self, df, ids=None):
        """Trainiert nur auf Merkmalen; ``ids`` ordnet die Bauteile zu.

        Falls ``ids`` fehlt, wird eine vorhandene ID-Spalte in ``df`` genutzt.
        ID und andere Zusatzspalten gehen niemals in die Distanz ein.
        """
        if ids is None:
            if "ID" not in df.columns:
                raise ValueError("Bauteil-IDs mit ids=... übergeben.")
            ids = df["ID"]
        ids = pd.Series(ids).reset_index(drop=True)
        if len(ids) != len(df) or ids.isna().any() or ids.duplicated().any():
            raise ValueError(
                "Bauteil-IDs müssen eindeutig, vollständig und zeilengleich sein."
            )

        X = df[self.features].copy()
        if X.isna().any().any():
            raise ValueError("Die verwendeten Merkmale enthalten fehlende Werte.")
        self.similarity_df = X.reset_index(drop=True)
        self.similarity_ids = ids

        self.similarity_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "knn",
                    NearestNeighbors(n_neighbors=self.n_neighbors, metric="euclidean"),
                ),
            ]
        )

        self.similarity_model.fit(self.similarity_df)

        return self

    def find_similar(self, data, n_neighbors=None):
        if self.similarity_model is None:
            raise ValueError("Ähnlichkeitsmodell wurde noch nicht trainiert.")

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        n = n_neighbors or self.n_neighbors

        distances, indices = self.similarity_model.named_steps["knn"].kneighbors(
            self.similarity_model.named_steps["scaler"].transform(data[self.features]),
            n_neighbors=n,
        )

        result = self.similarity_df.iloc[indices[0]].copy()
        result.insert(0, "ID", self.similarity_ids.iloc[indices[0]].to_numpy())
        result["distance"] = distances[0]

        return result.sort_values("distance").reset_index(drop=True)

    def plot_similarity_2d(self):
        """Zeigt alle trainierten Bauteile als interaktiven 2D-Ähnlichkeitsplot.

        MDS projiziert die euklidischen Distanzen aus demselben standardisierten
        Merkmalsraum, den ``find_similar`` verwendet. Die 2D-Abstände sind
        Näherungen; das KNN-Ranking bleibt im vollständigen Merkmalsraum.
        """
        if self.similarity_model is None or self.similarity_df is None:
            raise ValueError("Zuerst train_similarity() aufrufen.")
        if len(self.similarity_df) < 3:
            raise ValueError(
                "Für den 2D-Plot werden mindestens drei Bauteile benötigt."
            )

        scaler = self.similarity_model.named_steps["scaler"]
        scaled = scaler.transform(self.similarity_df)
        distance_matrix = pairwise_distances(scaled, metric="euclidean")
        embedding = MDS(
            n_components=2,
            dissimilarity="precomputed",
            random_state=42,
            n_init=4,
            max_iter=500,
            normalized_stress=False,
        ).fit_transform(distance_matrix)

        # Nächster Nachbar wird in der Originaldimension bestimmt.
        neighbor_distances = distance_matrix.copy()
        np.fill_diagonal(neighbor_distances, np.inf)
        nearest_index = np.argmin(neighbor_distances, axis=1)
        nearest_distance = neighbor_distances[
            np.arange(len(self.similarity_df)), nearest_index
        ]
        ids = self.similarity_ids.to_numpy()
        hover = np.column_stack((ids, ids[nearest_index], nearest_distance))

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=embedding[:, 0],
                y=embedding[:, 1],
                mode="markers",
                customdata=hover,
                marker=dict(
                    size=9,
                    color=nearest_distance,
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Nächster KNN-Abstand"),
                    line=dict(width=0.5, color="white"),
                ),
                hovertemplate=(
                    "<b>ID %{customdata[0]}</b><br>"
                    "Nächster Nachbar: ID %{customdata[1]}<br>"
                    "KNN-Abstand: %{customdata[2]:.3f}<br>"
                    "MDS 1: %{x:.2f}<br>MDS 2: %{y:.2f}<extra></extra>"
                ),
                name="Bauteile",
            )
        )
        fig.update_layout(
            title="Ähnlichkeit aller Bauteile (2D-Projektion der KNN-Distanzen)",
            xaxis_title="MDS 1 (dimensionslos)",
            yaxis_title="MDS 2 (dimensionslos)",
            template="plotly_white",
            hovermode="closest",
        )
        return fig
