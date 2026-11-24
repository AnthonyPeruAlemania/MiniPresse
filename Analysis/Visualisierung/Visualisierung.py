"""Heatmaps der Qualitätswinkel, gruppiert ausschließlich nach angegebenen Kategorien."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_winkel_heatmap(
    df: pd.DataFrame,
    kategorien: str | Sequence[str],
    target: str ,
    *,
    darstellung: str = "kombiniert",
    figsize: tuple[float, float] | None = None,
    show: bool = True,
) -> tuple[plt.Figure, pd.DataFrame]:
    """Zeigt Winkel-Mittelwert, Standardabweichung und Messanzahl je Kategorie.

    Es wird NUR nach den in ``kategorien`` übergebenen Spalten gruppiert.
    Keine Spalte (auch nicht ``Material``) wird automatisch ergänzt.

    Bei einer Kategorie: diese auf der Y-Achse, eine Winkel-Spalte auf X.
    Bei zwei Kategorien: erste Kategorie auf Y, zweite auf X.
    Bei mehr Kategorien: erste auf Y, restliche Kategorien kombiniert auf X.

    Parameter
    ---------
    df : pandas.DataFrame
        Eine Beobachtung pro Zeile.
    kategorien : str oder Sequenz[str]
        Spalte(n), nach denen gruppiert werden soll, z. B. ``"Material"``
        oder ``["Material", "Maschineneinstellung"]``.
    target : str
        Numerische Zielgröße (standardmäßig ``"Qualitaetswinkel"``).
    darstellung : {"kombiniert", "getrennt"}
        ``"kombiniert"``: Heatmap des Mittelwerts mit ``± Std`` und ``n``.
        ``"getrennt"``: Heatmaps für Mittelwert und Standardabweichung.
    figsize : (breite, hoehe) oder None
        Optionale Figurgröße in Zoll.
    show : bool
        Wenn True, ruft die Funktion ``plt.show()`` auf.

    Returns
    -------
    (fig, stats) : (matplotlib.figure.Figure, pandas.DataFrame)
        ``stats`` enthält die übergebenen Kategorie-Spalten sowie
        ``Mittelwert``, ``Std`` (Stichprobenstandardabweichung) und ``n``.
        Bei n=1 ist Std NaN.
    """
    if isinstance(kategorien, str):
        spalten = [kategorien]
    else:
        spalten = list(kategorien)

    if not spalten:
        raise ValueError("Bitte mindestens eine Kategorie angeben.")
    if any(not isinstance(s, str) for s in spalten):
        raise TypeError("Kategorien müssen Spaltennamen (Strings) sein.")
    if len(spalten) != len(set(spalten)):
        raise ValueError("Kategorien dürfen nicht doppelt angegeben werden.")
    if target in spalten:
        raise ValueError(f"'{target}' ist die Zielgröße, keine Kategorie.")
    if darstellung not in {"kombiniert", "getrennt"}:
        raise ValueError("darstellung muss 'kombiniert' oder 'getrennt' sein.")

    benoetigt = [*spalten, target]
    fehlend = [s for s in benoetigt if s not in df.columns]
    if fehlend:
        raise KeyError(f"Spalten im DataFrame nicht gefunden: {fehlend}")
    doppelt = df.columns[df.columns.duplicated()].unique().tolist()
    if any(s in doppelt for s in benoetigt):
        raise ValueError(
            f"Doppelte Spaltennamen im DataFrame: {doppelt}. "
            "Bitte die Spaltennamen vor der Auswertung bereinigen."
        )

    daten = df.loc[:, benoetigt].copy().reset_index(drop=True)
    daten[target] = pd.to_numeric(daten[target], errors="coerce")

    # Nur die übergebenen Kategorien für die Gruppierung nutzen.
    # String-Darstellung gewährleistet saubere Beschriftungen, auch bei NaN.
    for spalte in spalten:
        daten[spalte] = daten[spalte].astype("string").fillna("(fehlend)")

    stats = (
        daten.groupby(spalten, dropna=False, observed=True)[target]
        .agg(Mittelwert="mean", Std="std", n="count")
        .reset_index()
    )
    if stats.empty or not stats["n"].gt(0).any():
        raise ValueError(f"Keine gültigen {target} in den Daten vorhanden.")

    # Heatmap braucht zwei Achsen: bei nur einer Kategorie eine feste X-Spalte.
    plot_daten = stats.copy()
    y_spalte = spalten[0]
    x_spalte = "_Heatmap_Spalte"
    if len(spalten) == 1:
        plot_daten[x_spalte] = target
        x_label = ""
    elif len(spalten) == 2:
        plot_daten[x_spalte] = plot_daten[spalten[1]]
        x_label = spalten[1]
    else:
        plot_daten[x_spalte] = plot_daten[spalten[1:]].apply(
            lambda zeile: " | ".join(
                f"{spalte}={zeile[spalte]}" for spalte in spalten[1:]
            ),
            axis=1,
        )
        x_label = " / ".join(spalten[1:])

    def pivot(werte: str) -> pd.DataFrame:
        return plot_daten.pivot(index=y_spalte, columns=x_spalte, values=werte)

    mean_pivot = pivot("Mittelwert")
    std_pivot = pivot("Std").reindex_like(mean_pivot)
    n_pivot = pivot("n").reindex_like(mean_pivot)

    hoehe = max(3.5, 0.8 * len(mean_pivot.index) + 2)
    breite = max(7, 1.8 * len(mean_pivot.columns) + 2)

    if darstellung == "kombiniert":
        labels = pd.DataFrame("", index=mean_pivot.index, columns=mean_pivot.columns)
        for zeile in mean_pivot.index:
            for spalte in mean_pivot.columns:
                m = mean_pivot.loc[zeile, spalte]
                sd = std_pivot.loc[zeile, spalte]
                n = n_pivot.loc[zeile, spalte]
                if pd.notna(m):
                    sd_text = f"{sd:.2f}°" if pd.notna(sd) else "–"
                    labels.loc[zeile, spalte] = f"{m:.2f}°\n± {sd_text}\nn={int(n)}"

        fig, ax = plt.subplots(figsize=figsize or (breite, hoehe))
        sns.heatmap(
            mean_pivot, annot=labels, fmt="", cmap="coolwarm",
            linewidths=0.5,
            cbar_kws={"label": f"Mittlerer {target}"},
            ax=ax,
        )
        ax.set_title(f"{target}: Mittelwert ± Standardabweichung (n)")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_spalte)
        ax.tick_params(axis="x", labelrotation=45)
    else:
        fig, axes = plt.subplots(1, 2, figsize=figsize or (2 * breite, hoehe))
        labels = pd.DataFrame("", index=mean_pivot.index, columns=mean_pivot.columns)
        for zeile in mean_pivot.index:
            for spalte in mean_pivot.columns:
                m = mean_pivot.loc[zeile, spalte]
                n = n_pivot.loc[zeile, spalte]
                if pd.notna(m):
                    labels.loc[zeile, spalte] = f"{m:.2f}°\nn={int(n)}"

        sns.heatmap(
            mean_pivot, annot=labels, fmt="", cmap="coolwarm",
            linewidths=0.5, ax=axes[0],
        )
        axes[0].set_title(f"Mittlerer {target}")
        if std_pivot.notna().any().any():
            sns.heatmap(
                std_pivot, annot=True, fmt=".2f", cmap="YlOrRd",
                linewidths=0.5, ax=axes[1],
            )
        else:
            axes[1].text(
                0.5, 0.5,
                "Keine Standardabweichungen berechenbar\n(n < 2 je Gruppe)",
                ha="center", va="center", transform=axes[1].transAxes,
            )
            axes[1].set_xticks([])
            axes[1].set_yticks([])
        axes[1].set_title("Standardabweichung")
        for ax in axes:
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_spalte)
            ax.tick_params(axis="x", labelrotation=45)

    fig.tight_layout()
    if show:
        plt.show()
    return fig, stats
