"""Analyse eines V-Gesenkbiegezyklus auf Basis der vorhandenen DataAcquisition.py.

Voraussetzung:
    DataAcquisition.py  (mit Bauteil, read_press_data, get_ids)
    v_biegen_analyse.py  (Phasenerkennung und Kennwerte)

Verwendung in Jupyter:
    from DataAcquisition import Bauteil
    from v_biegen_bauteil import analyse_bauteil

    erg = analyse_bauteil(Bauteil(42), force_to_N=1000.0)
    display(erg.kennwerte.to_frame(name="Wert"))
    erg.fig_zeit.show()
    erg.fig_weg.show()

Aufruf in der Konsole:
    python v_biegen_bauteil.py --id 42 --force-to-N 1000
    python v_biegen_bauteil.py --all --L 80 --b 30 --s 1.5

Standard-Einheiten der Analysedaten: Zeit s, Kraft N, Position mm.
Unbedingt die Einheiten der Presse prüfen (Force ist eventuell kN!).
Der errechnete E-Wert ist nur eine 3-Punkt-Näherung, kein validierter Werkstoffmodul.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import importlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from modelling.modelling.v_biegen_analyse import Parameter, analyse, plot_results

SENSOREN = ["Time", "Force", "Position", "Velocity", "Torque", "NH", "p_soll", "p_ist"]


@dataclass
class Ergebnis:
    ID: int
    daten: pd.DataFrame
    kennwerte: pd.Series
    grenzen: dict[str, int | None]
    hinweise: list[str]
    fig_zeit: go.Figure
    fig_weg: go.Figure
    ausgabeordner: Path


def _to_numeric(series: pd.Series) -> pd.Series:
    """Zahlen mit deutschem Komma oder Dezimalpunkt ohne Quelldatei-Änderung lesen."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    # Zeitspalte wird nicht hiermit konvertiert.
    s = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def _time_to_seconds(series: pd.Series) -> np.ndarray:
    """Datetime aus read_press_data in Sekunden ab Messbeginn konvertieren.

    Bei Dateien mit reiner Uhrzeit: Mitternachtswechsel korrigieren. Bei
    tatsächlichen Datumsangaben erfolgt keine solche künstliche Korrektur.
    """
    if pd.api.types.is_numeric_dtype(series):
        t = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        valid = np.flatnonzero(np.isfinite(t))
        if not len(valid):
            raise ValueError("Time enthält keine gültigen Zeitwerte.")
        t = t - t[valid[0]]
    else:
        if pd.api.types.is_datetime64_any_dtype(series):
            dt = pd.to_datetime(series, errors="coerce")
        else:
            dt = pd.to_datetime(series, format="%y.%m.%d %H:%M:%S,%f", errors="coerce")
            if dt.isna().any():
                dt_alt = pd.to_datetime(series, format="%H:%M:%S,%f", errors="coerce")
                dt = dt.fillna(dt_alt)
        valid = dt.dropna()
        if valid.empty:
            raise ValueError("Time enthält keine gültigen Datums-/Uhrzeitwerte.")
        t = (dt - valid.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
        if dt.dropna().dt.year.eq(1900).all():
            # Reine Uhrzeit ohne Datum: Roll-over 23:59 -> 00:00.
            delta = np.diff(t)
            wraps = np.r_[False, np.isfinite(delta) & (delta < -(12 * 3600))]
            t += np.cumsum(wraps) * 86400

    valid_t = t[np.isfinite(t)]
    if len(valid_t) < 60:
        raise ValueError("Zu wenige gültige Zeitwerte für die Analyse (mindestens 60).")
    if np.any(np.diff(valid_t) < 0):
        raise ValueError(
            "Time ist nicht chronologisch; mehrere Zyklen/Resets oder defekte Zeitstempel?"
        )
    return t


def normalisiere_prozessdaten(
    pressdaten: pd.DataFrame,
    *,
    force_to_N: float = 1.0,
    position_to_mm: float = 1.0,
) -> pd.DataFrame:
    """Prozessdaten-Format unverändert einlesen; Analysespalten hinzufügen.

    Enthaltene Quellspalten (Time, Force, Position, Velocity ...) werden
    beibehalten. Es wird nichts an den Originaldateien überschrieben.
    """
    if pressdaten is None or pressdaten.empty:
        raise ValueError("Bauteil.Prozessdaten liefert keine Messwerte.")
    missing = [c for c in ("Time", "Force", "Position") if c not in pressdaten]
    if missing:
        raise ValueError(
            f"Fehlende Pressendaten-Spalten: {missing}. Erwartet: {SENSOREN}"
        )
    if force_to_N <= 0 or position_to_mm <= 0:
        raise ValueError("Einheitenfaktoren müssen positiv sein.")

    df = pressdaten.copy()
    df["time_s"] = _time_to_seconds(df["Time"])
    df["force_N"] = _to_numeric(df["Force"]) * force_to_N
    df["stroke_mm"] = _to_numeric(df["Position"]) * position_to_mm

    for c in ["Velocity", "Torque", "NH", "p_soll", "p_ist"]:
        if c in df:
            df[c] = _to_numeric(df[c])
    return df


def analyse_bauteil(
    bauteil: Any,
    *,
    force_to_N: float = 1.0,
    position_to_mm: float = 1.0,
    L_mm: float | None = None,
    b_mm: float | None = None,
    s_mm: float | None = None,
    machine_k_N_mm: float | None = None,
    parameter: Parameter | None = None,
    ausgabe: Path | str = Path("Auswertung") / "V_Biegen",
) -> Ergebnis:
    """Führt für ein vorhandenes DataAcquisition.Bauteil die Auswertung aus."""
    if not hasattr(bauteil, "ID") or not hasattr(bauteil, "Prozessdaten"):
        raise TypeError("Bitte eine Instanz von DataAcquisition.Bauteil übergeben.")

    pressdaten = bauteil.Prozessdaten  # benutzt intern read_press_data(..., bauteil.ID)
    raw = normalisiere_prozessdaten(
        pressdaten, force_to_N=force_to_N, position_to_mm=position_to_mm
    )
    daten, kennwerte, grenzen, hinweise = analyse(
        raw,
        par=parameter or Parameter(),
        L_mm=L_mm,
        b_mm=b_mm,
        s_mm=s_mm,
        machine_k_N_mm=machine_k_N_mm,
    )
    ID = int(bauteil.ID)
    kennwerte["ID"] = ID
    try:
        # Qualitätsdaten sind optional. Kein Abbruch, falls die Datei fehlt.
        winkel = bauteil.Qualitaetsdaten
        if winkel is not None:
            kennwerte["Qualitaetswinkel"] = float(winkel)
    except (FileNotFoundError, OSError, KeyError, ValueError, IndexError) as exc:
        hinweise.append(f"Qualitätsdaten nicht lesbar: {exc}")

    folder = Path(ausgabe) / f"ID{ID}"
    folder.mkdir(parents=True, exist_ok=True)
    daten.to_csv(folder / "phasen.csv", index=False, sep=";")
    kennwerte.rename_axis("Kennwert").to_csv(folder / "kennwerte.csv", sep=";")

    grenzzeilen = []
    for name, i in grenzen.items():
        grenzzeilen.append(
            {
                "Grenze": name,
                "Index": i,
                "Zeit_s": (float(daten["time_s"].iloc[i]) if i is not None else np.nan),
                "Position_mm": (
                    float(daten["stroke_mm"].iloc[i]) if i is not None else np.nan
                ),
                "Kraft_N": (
                    float(daten["force_corrected_N"].iloc[i])
                    if i is not None
                    else np.nan
                ),
            }
        )
    pd.DataFrame(grenzzeilen).to_csv(folder / "grenzen.csv", index=False, sep=";")

    fig_zeit, fig_weg = plot_results(daten, grenzen, folder)
    (folder / "hinweise.txt").write_text("\n".join(hinweise) + "\n", encoding="utf-8")
    return Ergebnis(ID, daten, kennwerte, grenzen, hinweise, fig_zeit, fig_weg, folder)


def analyse_ids(
    ids: list[int],
    *,
    modul: str = "DataAcquisition",
    ausgabe: Path | str = Path("Auswertung") / "V_Biegen",
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analysiert viele Bauteile; schreibt außerdem eine Kennwert-Gesamttabelle."""
    da = importlib.import_module(modul)
    records, errors = [], []
    for ID in sorted(set(ids)):
        try:
            erg = analyse_bauteil(da.Bauteil(int(ID)), ausgabe=ausgabe, **kwargs)
            records.append(erg.kennwerte.to_dict())
            print(f"ID{ID}: Phasen exportiert -> {erg.ausgabeordner}")
            for note in erg.hinweise:
                print(f"  Hinweis: {note}")
        except (ValueError, TypeError, FileNotFoundError, OSError, KeyError) as exc:
            errors.append({"ID": int(ID), "Fehler": str(exc)})
            print(f"ID{ID}: Analyse nicht möglich: {exc}")
    out = Path(ausgabe)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(records)
    if not summary.empty:
        summary["ID"] = pd.to_numeric(summary["ID"]).astype("Int64")
    fails = pd.DataFrame(errors, columns=["ID", "Fehler"])
    summary.to_csv(out / "kennwerte_alle.csv", index=False, sep=";")
    fails.to_csv(out / "fehler.csv", index=False, sep=";")
    return summary, fails


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ids_group = ap.add_mutually_exclusive_group(required=True)
    ids_group.add_argument("--id", type=int, help="Einzelne Bauteil-ID")
    ids_group.add_argument(
        "--all", action="store_true", help="Alle vorhandenen IDs analysieren"
    )
    ap.add_argument(
        "--module", default="DataAcquisition", help="Name deines Datenmoduls"
    )
    ap.add_argument(
        "--force-to-N",
        type=float,
        default=1.0,
        help="Multiplikator für Force -> N (z.B. 1000, wenn Force in kN)",
    )
    ap.add_argument(
        "--position-to-mm",
        type=float,
        default=1.0,
        help="Multiplikator für Position -> mm",
    )
    ap.add_argument("--L", type=float, help="Stützweite [mm], nur E-Näherung")
    ap.add_argument("--b", type=float, help="Blechbreite [mm], nur E-Näherung")
    ap.add_argument("--s", type=float, help="Blechdicke [mm], nur E-Näherung")
    ap.add_argument("--machine-k", type=float, help="Maschinensteifigkeit [N/mm]")
    ap.add_argument("--smooth-window", type=int, default=21)
    ap.add_argument("--out", type=Path, default=Path("Auswertung") / "V_Biegen")
    args = ap.parse_args()

    da = importlib.import_module(args.module)
    ids = da.get_ids() if args.all else [args.id]
    if not ids:
        ap.error("Keine Messdateien mit ID gefunden.")
    summary, fails = analyse_ids(
        ids,
        modul=args.module,
        ausgabe=args.out,
        force_to_N=args.force_to_N,
        position_to_mm=args.position_to_mm,
        L_mm=args.L,
        b_mm=args.b,
        s_mm=args.s,
        machine_k_N_mm=args.machine_k,
        parameter=Parameter(smooth_window=args.smooth_window),
    )
    print(f"Fertig: {len(summary)} analysiert, {len(fails)} fehlgeschlagen.")
    if len(fails):
        print(f"Fehlerliste: {args.out / 'fehler.csv'}")


def postprocess_kennwerte(df):
    """WEnn kein PRägen gefunden ist, NAN ersetzten"""

    # Fehlende Werte anhand anderer Spalten ersetzen
    df["F_praegen_max_N"] = df["F_praegen_max_N"].fillna(df["F_max_N"])
    df["t_praegen_start_s"] = df["t_praegen_start_s"].fillna(df["t_rueckzug_start_s"])
    df["u_praegen_start_mm"] = df["u_praegen_start_mm"].fillna(df["u_max_mm"])

    # Fehlende Werte durch 0 ersetzen
    df["W_praegen_mJ"] = df["W_praegen_mJ"].fillna(0)
    df["dauer_praegen_s"] = df["dauer_praegen_s"].fillna(0)

    return df


def describe_missing_values(df):
    """
    Analysiere auftretende NaNs
    """
    columns_with_nan = df.columns[df.isna().any()].tolist()
    ids_with_nan = df.loc[df.isna().any(axis=1), "ID"].tolist()

    print(
        f"Kennwerte mit NaN: {columns_with_nan} \n Betroffene Bauteil-IDs: {ids_with_nan}"
    )


if __name__ == "__main__":
    main()
