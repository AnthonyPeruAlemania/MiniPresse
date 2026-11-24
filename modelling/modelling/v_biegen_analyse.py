"""Automatische Phasenerkennung und Prozesskennwerte beim V-Gesenkbiegen.

Eingabe: CSV mit time_s, force_N, stroke_mm; ein vollständiger Biegezyklus.
Ausgabe: phasen.csv, kennwerte.csv, signal_phasen.html, kraft_weg.html.

Start:
  python v_biegen_analyse.py messung.csv --L 20 --b 30 --s 1.5
  python v_biegen_analyse.py --demo

Achtung: Die E-Formel ist die einfache 3-Punkt-Balkennäherung und für
reales V-Gesenkbiegen ohne Modell-/Nachgiebigkeitskorrektur nicht validiert.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.signal import find_peaks, savgol_filter


@dataclass
class Parameter:
    # Relative Schwellwerte: bei echten Daten anhand der Abtastrate validieren.
    smooth_window: int = 21          # ungerade Samplezahl
    contact_frac: float = 0.01       # 1 % der Maximalkraft, mindestens 6 sigma
    emboss_drop_frac: float = 0.08   # Min. Abfall von frühem Kraftmaximum
    emboss_rise_frac: float = 0.18   # Min. Endanstieg zum Prägepeak
    elastic_deviation_frac: float = 0.04
    min_r2: float = 0.96


def _smooth(a: np.ndarray, desired: int) -> np.ndarray:
    n = len(a)
    w = min(max(5, desired | 1), n if n % 2 else n - 1)
    if w < 5:
        return a.copy()
    return savgol_filter(a, window_length=w, polyorder=2, mode="interp")


def _first_run(mask: np.ndarray, n_stable: int = 3):
    if len(mask) < n_stable:
        return None
    indices = np.flatnonzero(np.convolve(mask.astype(int),
                       np.ones(n_stable, dtype=int), mode="valid") == n_stable)
    return int(indices[0]) if indices.size else None


def _fit_line(x, y):
    if len(x) < 4 or np.ptp(x) < 1e-10:
        return None
    k, offset = np.polyfit(x, y, 1)
    prediction = k * x + offset
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - np.sum((y - prediction) ** 2) / ss_tot if ss_tot > 0 else np.nan
    return float(k), float(offset), float(r2)


def _first_loading_shoulder(
    force: np.ndarray, contact: int, free_end: int, sigma: float
) -> int:
    """Erstes deutliches Kraftmaximum vor dem Ende des Freibiegens.

    Ein später Prägepeak darf die Auswahl der ersten Kraftflanke nicht
    bestimmen, auch wenn keine separate Prägephase erkannt wurde.
    """
    end = max(contact + 1, free_end)
    segment = force[contact:end]
    if len(segment) < 2:
        return contact
    global_peak = float(np.max(segment))
    peaks, _ = find_peaks(
        segment,
        prominence=max(6.0 * sigma, 0.03 * global_peak),
        distance=8,
    )
    return contact + int(peaks[0] if len(peaks) else np.argmax(segment))


def _first_linear_window(
    force: np.ndarray,
    stroke: np.ndarray,
    contact: int,
    shoulder: int,
    min_r2: float,
) -> tuple[int, int, float, float, float] | None:
    """Längstes lineares Fenster auf der ersten ansteigenden Kraftflanke.

    Die Suche beginnt nahe dem Kontakt. Eine Mindestlänge und ein
    Mindestkraftanstieg verhindern zufällig hohe R²-Werte kurzer Fenster.
    """
    min_points = 8
    if shoulder - contact + 1 < min_points:
        return None
    last_start = min(contact + 12, contact + (shoulder - contact) // 3,
                     shoulder - min_points + 1)
    min_rise = 0.08 * max(float(force[shoulder]), 0.0)
    best = None
    best_score = None
    for start in range(contact, last_start + 1):
        for end in range(start + min_points - 1, shoulder + 1):
            if force[end] - force[start] < min_rise:
                continue
            fit = _fit_line(stroke[start:end + 1], force[start:end + 1])
            if fit is None:
                continue
            slope, offset, r2 = fit
            if slope <= 0 or not np.isfinite(r2) or r2 < min_r2:
                continue
            score = (end - start + 1, r2, -start)
            if best_score is None or score > best_score:
                best_score = score
                best = (start, end, slope, offset, r2)
    return best


def analyse(df_input: pd.DataFrame, par: Parameter = Parameter(),
            L_mm: float | None = None, b_mm: float | None = None,
            s_mm: float | None = None, machine_k_N_mm: float | None = None):
    needed = ["time_s", "force_N", "stroke_mm"]
    if not set(needed).issubset(df_input):
        raise ValueError(f"Erforderliche Spalten: {needed}")
    # Auch andere Pressensensoren (Velocity, Torque, ...) beibehalten.
    df = df_input.copy()
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = (df.replace([np.inf, -np.inf], np.nan)
            .dropna(subset=needed).sort_values("time_s")
            .drop_duplicates("time_s").reset_index(drop=True))
    if len(df) < 60:
        raise ValueError("Mindestens 60 gültige Messpunkte benötigt.")
    if np.any(np.diff(df["time_s"]) <= 0):
        raise ValueError("Die Zeitwerte müssen eindeutig aufsteigend sein.")

    t = df["time_s"].to_numpy()
    raw_force = df["force_N"].to_numpy()
    raw_u = df["stroke_mm"].to_numpy()
    n = len(t)
    nbase = max(8, n // 20)
    baseline = float(np.median(raw_force[:nbase]))
    centered = raw_force - baseline
    force_sign = 1.0 if abs(np.max(centered)) >= abs(np.min(centered)) else -1.0
    F = _smooth(centered * force_sign, par.smooth_window)
    sigma = float(1.4826 * np.median(np.abs(centered[:nbase] -
                                    np.median(centered[:nbase]))))
    sigma = max(sigma, 1e-9)
    Fpeak = float(np.max(F))
    if Fpeak <= 20 * sigma:
        raise ValueError("Kein ausreichend deutliches Kraftsignal gegenüber dem Grundrauschen.")

    u0 = float(np.median(raw_u[:nbase]))
    dpos = np.max(raw_u) - u0
    dneg = u0 - np.min(raw_u)
    direction = 1.0 if dpos >= dneg else -1.0
    u = _smooth(direction * (raw_u - u0), par.smooth_window)
    urange = np.ptp(u)
    if urange <= 1e-8:
        raise ValueError("Kein veränderlicher Stempelweg festgestellt.")

    notes = []
    thr = max(6.0 * sigma, par.contact_frac * Fpeak)
    contact_rel = _first_run(F > thr, 3)
    if contact_rel is None:
        raise ValueError("Keinen stabilen Kontaktbeginn erkannt.")
    contact = contact_rel

    peak = int(np.argmax(F))
    if peak <= contact + 10:
        raise ValueError("Kein ausreichend langer Belastungsabschnitt vor dem Kraftmaximum.")

    # Kraftabbau nach dem Präge-/Prozessmaximum: mindestens 12 % Kraftabfall.
    drop_rel = _first_run(F[peak + 1:] < 0.88 * Fpeak, 3)
    release_by_force = None
    if drop_rel is not None:
        crossing = peak + 1 + drop_rel
        # Wichtig: Beim Freibiegen kann die Kraft lange vor dem Rückzug
        # abfallen! Eine Entlastung durch Kraftabfall darf deshalb nur
        # im letzten Wegabschnitt erkannt werden.
        u_at_contact = u[contact]
        late_limit = u_at_contact + 0.90 * (np.max(u) - u_at_contact)
        if u[peak] >= late_limit and u[crossing] >= late_limit:
            # Beginn des starken Abstiegs, nicht erst die 88%-Schwelle.
            preceding = np.where(F[peak:crossing + 1] >= 0.92 * Fpeak)[0]
            release_by_force = (peak + int(preceding[-1]) + 1
                                if len(preceding) else crossing)

    # Rückzug durch nennenswerte Rückbewegung (ohne Scheinwechsel durch Rauschen).
    maximum_u_index = int(np.argmax(u))
    tol_u = max(0.003 * urange, 0.0001)
    rev_rel = _first_run(u[maximum_u_index + 1:] < (u[maximum_u_index] - tol_u), 3)
    reversal = (maximum_u_index + 1 + rev_rel) if rev_rel is not None else None
    # Nur plausible Wechsel um/nach dem Kraftmaximum berücksichtigen.
    candidates = [v for v in (release_by_force, reversal)
                  if v is not None and v >= peak - 2]
    unload = min(candidates) if candidates else n - 1
    if not candidates:
        notes.append("Rückzug nicht eindeutig erkannt (Messung evtl. unvollständig).")
    unload = max(peak + 1, min(unload, n - 1))

    finish_rel = _first_run(F[unload:] < thr, 4)
    finish = unload + finish_rel if finish_rel is not None else n
    if finish_rel is None:
        notes.append("Rückzug erreicht in den Daten nicht das Grundniveau.")

    # Prägebeginn: letztes signifikantes Tal zwischen frühem Freiform-Kraftbuckel
    # und finalem Kraftmaximum. Ohne ein solches Tal -> nicht eindeutig erkennbar.
    emboss = None
    segment = F[contact:peak + 1]
    valleys, _ = find_peaks(-segment,
                            prominence=max(par.emboss_drop_frac / 2 * Fpeak,
                                           6 * sigma),
                            distance=max(3, (peak - contact) // 50))
    for v_rel in valleys[::-1]:
        v = contact + int(v_rel)
        prior_peak = np.max(F[contact:v]) if v > contact else F[v]
        progressed = (u[v] - u[contact]) / max(urange, 1e-12)
        if (v > contact + 0.45 * (peak - contact)
            and progressed > 0.4
            and prior_peak - F[v] >= par.emboss_drop_frac * Fpeak
            and F[peak] - F[v] >= par.emboss_rise_frac * Fpeak):
            emboss = v
            break
    if emboss is None:
        notes.append("Keine ausgeprägte Prägephase detektiert; Prägen kann fehlen "
                     "oder ohne Krafttal auftreten.")

    free_end = emboss if emboss is not None else unload
    free_max = float(np.max(F[contact:max(contact+1, free_end)]))
    shoulder = _first_loading_shoulder(F, contact, free_end, sigma)
    linear_window = _first_linear_window(F, u, contact, shoulder, par.min_r2)
    yield_idx = None
    k_el, intercept, r2 = (np.nan, np.nan, np.nan)
    if linear_window is not None:
        fit_start, fit_end, k_el, intercept, r2 = linear_window
        # Die elastisch/plastische Grenze wird erst bei einer anhaltenden
        # Abweichung nach dem linearen Anfangsfenster gemeldet.
        deviation = (k_el * u + intercept) - F
        eps = max(par.elastic_deviation_frac * float(F[shoulder]), 5 * sigma)
        search_from = fit_end + 1
        search_stop = min(free_end, shoulder + max(12, (shoulder-contact) // 2))
        rel = _first_run(deviation[search_from:search_stop] > eps,
                         max(3, (free_end-contact) // 100))
        if rel is not None:
            yield_idx = search_from + rel
    else:
        notes.append("Kein ausreichend langer linearer Anfangsanstieg gefunden.")
    if yield_idx is None:
        notes.append("Elastisch/plastisch-Grenze nicht sicher erkannt; "
                     "Biegemodul wird nicht als belastbar ausgegeben.")

    phase = np.full(n, "Nachlauf", dtype=object)
    phase[:contact] = "Anfahrt"
    phase[contact:free_end] = "Plastisches Freibiegen (inkl. unklarem Anfang)"
    if yield_idx is not None:
        phase[contact:yield_idx] = "Elastisches Biegen"
        phase[yield_idx:free_end] = "Plastisches Freibiegen"
    if emboss is not None:
        phase[emboss:unload] = "Prägen"
    phase[unload:finish] = "Rückzug"

    df["force_corrected_N"] = F
    df["stroke_loading_mm"] = u
    df["phase"] = phase

    def work(start, stop):
        if stop - start < 2:
            return float("nan")
        # Grenzpunkte gemeinsam verwenden, damit sich Teilintegrale addieren.
        # Integral F du, dimensionsbehaftet in N*mm = mJ.
        integrate = getattr(np, "trapezoid", None)
        if integrate is None:
            integrate = np.trapz
        return float(integrate(F[start:min(stop + 1, n)],
                               u[start:min(stop + 1, n)]))

    metrics = {
        "kontakt_t_s": float(t[contact]),
        "kontakt_u_mm": float(u[contact]),
        "F_max_N": float(F[peak]),
        "F_freibiegen_max_N": free_max,
        "F_praegen_max_N": float(F[emboss:unload].max()) if emboss is not None else np.nan,
        "t_praegen_start_s": float(t[emboss]) if emboss is not None else np.nan,
        "u_praegen_start_mm": float(u[emboss]) if emboss is not None else np.nan,
        "t_rueckzug_start_s": float(t[unload]),
        "u_max_mm": float(np.max(u)),
        "t_elastisch_ende_s": float(t[yield_idx]) if yield_idx is not None else np.nan,
        "F_elastisch_ende_N": float(F[yield_idx]) if yield_idx is not None else np.nan,
        "k_el_N_pro_mm": k_el if yield_idx is not None else np.nan,
        "R2_elastisch": r2 if yield_idx is not None else np.nan,
        "W_freibiegen_mJ": work(contact, emboss if emboss is not None else unload),
        "W_praegen_mJ": work(emboss, unload) if emboss is not None else np.nan,
        "W_rueckzug_mJ": work(unload, finish),
        "W_gesamt_zyklus_mJ": work(contact, finish),
        "t_gesamt_kontakt_s": float(t[min(finish,n-1)] - t[contact]),
    }
    if yield_idx is not None:
        metrics["W_elastisch_mJ"] = work(contact, yield_idx)
        metrics["W_plastisch_frei_mJ"] = work(yield_idx, free_end)
    # Zeitdauern nach den automatisch erkannten Phasengrenzen.
    if yield_idx is not None:
        metrics["dauer_elastisch_s"] = float(t[yield_idx] - t[contact])
        metrics["dauer_plastisches_freibiegen_s"] = float(t[free_end] - t[yield_idx])
    else:
        metrics["dauer_elastisch_s"] = np.nan
        metrics["dauer_plastisches_freibiegen_s"] = np.nan
    metrics["dauer_praegen_s"] = float(t[unload] - t[emboss]) if emboss is not None else np.nan
    metrics["dauer_rueckzug_s"] = float(t[min(finish, n-1)] - t[unload])

    # Maschinensteifigkeit in Serie: 1/k_probe = 1/k_mess - 1/k_maschine.
    # Korrektur der Nachgiebigkeit, nicht der veränderlichen V-Werkzeuggeometrie.
    metrics["k_el_korrigiert_N_pro_mm"] = np.nan
    metrics["E_3punkt_naeherung_GPa"] = np.nan
    if yield_idx is not None and k_el > 0:
        k_corrected = k_el
        if machine_k_N_mm is not None:
            if machine_k_N_mm <= k_el:
                notes.append("Maschinensteifigkeit muss größer als gemessene "
                             "Steifigkeit sein; E nicht berechnet.")
                k_corrected = np.nan
            else:
                k_corrected = 1 / (1 / k_el - 1 / machine_k_N_mm)
        metrics["k_el_korrigiert_N_pro_mm"] = float(k_corrected)
        if all(x is not None and x > 0 for x in (L_mm, b_mm, s_mm)):
            metrics["E_3punkt_naeherung_GPa"] = (
                L_mm ** 3 * k_corrected / (4 * b_mm * s_mm ** 3) / 1000
            )
            notes.append("E: einfache 3-Punkt-Balkennäherung, kein validierter "
                         "V-Gesenk-Werkstoffmodul.")

    boundaries = {
        "Kontakt": contact, "Elastisch/Plastisch": yield_idx,
        "Prägen": emboss, "Rückzug": unload,
        "Kontaktende": finish if finish < n else None,
    }
    return df, pd.Series(metrics, name="Wert"), boundaries, notes


def plot_results(df: pd.DataFrame, boundaries: dict, out: Path):
    t = df["time_s"].to_numpy()
    F = df["force_corrected_N"].to_numpy()
    u = df["stroke_loading_mm"].to_numpy()
    phase = df["phase"].to_numpy()
    colors = {
        "Anfahrt": "#949ba7", "Elastisches Biegen": "#3b82f6",
        "Plastisches Freibiegen": "#10b981",
        "Plastisches Freibiegen (inkl. unklarem Anfang)": "#10b981",
        "Prägen": "#f59e0b", "Rückzug": "#ef476f", "Nachlauf": "#949ba7",
    }
    f1 = go.Figure()
    f1.add_scatter(x=t, y=F, mode="lines", line=dict(color="gray", width=1),
                   name="Kraft (geglättet)", opacity=0.5)
    for name in pd.unique(phase):
        idxs = np.flatnonzero(phase == name)
        if not len(idxs):
            continue
        f1.add_scatter(x=t[idxs], y=F[idxs], mode="markers", name=name,
                       marker=dict(size=4, color=colors[name]))
    for label, idx in boundaries.items():
        if idx is not None:
            f1.add_vline(x=float(t[idx]), line_dash="dot",
                         line_color="rgba(50,50,50,0.5)")
            f1.add_annotation(x=float(t[idx]), y=1, xref="x", yref="paper",
                              text=label, showarrow=False, textangle=-90,
                              yanchor="top", font=dict(size=10))
    f1.update_layout(title="Automatische Phasenerkennung – Kraft/Zeit",
                     xaxis_title="Zeit [s]", yaxis_title="Kraft [N]",
                     template="plotly_white")
    f1.write_html(out / "signal_phasen.html")

    f2 = go.Figure()
    for name in pd.unique(phase):
        idxs = np.flatnonzero(phase == name)
        if len(idxs):
            f2.add_scatter(x=u[idxs], y=F[idxs], mode="markers", name=name,
                           marker=dict(size=4, color=colors[name]))
    f2.update_layout(title="Kraft-Weg-Diagramm", xaxis_title="Stempelweg [mm]",
                     yaxis_title="Kraft [N]", template="plotly_white")
    f2.write_html(out / "kraft_weg.html")
    return f1, f2


def demo_data():
    rng = np.random.default_rng(8)
    t = np.linspace(0, 10, 2001)
    u = np.piecewise(t,
       [t < 1, (t >= 1) & (t < 6), (t >= 6) & (t < 6.5),
        (t >= 6.5) & (t < 8.2), t >= 8.2],
       [lambda tt: 0.2 * tt,
        lambda tt: 0.2 + 2 * (tt - 1), 10.2,
        lambda tt: 10.2 - 10 * (tt - 6.5) / 1.7, 0.2])
    u_contact = np.maximum(0, u - 0.2)
    loading = (t >= 1) & (t < 6.5)
    F = np.zeros(len(t))
    w = u_contact[loading]
    F[loading] = np.piecewise(w,
       [w < 1, (w >= 1) & (w < 4), (w >= 4) & (w < 9), w >= 9],
       [lambda x: 180 * x,
        lambda x: 180 + 110 * (1-np.exp(-(x-1))),
        lambda x: 284 - 30 * (x-4),
        lambda x: 134 + 666 * (x-9)])
    unloading = (t >= 6.5) & (t < 8.2)
    F[unloading] = 700 * (u_contact[unloading] / 10) ** 4
    F += rng.normal(0, 1.8, len(t))
    u += rng.normal(0, 0.002, len(t))
    return pd.DataFrame({"time_s": t, "force_N": F, "stroke_mm": u})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="?", type=Path)
    ap.add_argument("--demo", action="store_true", help="Beispieldaten generieren")
    ap.add_argument("--L", type=float, help="Stützweite in mm")
    ap.add_argument("--b", type=float, help="Blechbreite in mm")
    ap.add_argument("--s", type=float, help="Blechdicke in mm")
    ap.add_argument("--machine-k", type=float, help="Maschinensteifigkeit N/mm")
    ap.add_argument("--smooth-window", type=int, default=21,
                    help="Glättungsfenster, ungerade Anzahl Samples")
    ap.add_argument("--sep", default=",", help="CSV-Trennzeichen, z.B. ';'")
    ap.add_argument("--decimal", default=".", help="Dezimalzeichen, z.B. ','")
    ap.add_argument("--out", type=Path, default=Path("auswertung"))
    args = ap.parse_args()
    if not args.demo and args.csv is None:
        ap.error("CSV-Datei angeben oder --demo verwenden.")
    raw = demo_data() if args.demo else pd.read_csv(args.csv, sep=args.sep, decimal=args.decimal)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    result, metrics, bounds, notes = analyse(
        raw, Parameter(smooth_window=args.smooth_window),
        L_mm=args.L, b_mm=args.b, s_mm=args.s, machine_k_N_mm=args.machine_k)
    result.to_csv(out / "phasen.csv", index=False)
    metrics.rename_axis("Kennwert").to_csv(out / "kennwerte.csv")
    plot_results(result, bounds, out)
    print(metrics.to_string())
    print("\nErkannte Übergänge:")
    for label, i in bounds.items():
        print(f"  {label:20s}: {result['time_s'].iloc[i]:.3f} s" if i is not None
              else f"  {label:20s}: nicht erkannt")
    if notes:
        print("\nHinweise:\n" + "\n".join("- " + n for n in notes))
    print(f"\nAusgabeordner: {out.resolve()}")


if __name__ == "__main__":
    main()
