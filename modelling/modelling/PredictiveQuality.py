"""Sammlung KI-Modell"""

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

feature_cols = ["mean", "std", "min", "max", "rms", "median", "peak_to_peak", "slope"]


class KNN:
    def __init__(self, n_neighbors: int = 3):
        self.model = make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=n_neighbors)
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        self.model.predict(X)

    def similarity(self, X):
        modell = self.model.named_steps["kneighborsclassifier"]
        scaler = self.model.named_steps["standardscaler"]

        X_neu_scaled = scaler.transform(X)
        X_train_scaled = scaler.transform(df[feature_cols])

        abstaende, indices = modell.kneighbors(X_neu_scaled)

        nachbarn = df.iloc[indices[0]][["name", "label"]].copy()
        nachbarn["abstand"] = abstaende[0]
