"""Beeinhaltet Funktionen für Datenvorverarbeitung"""

import numpy as np
import pandas as pd

import DataAcquisition as DAQ


def transform_position_signal(position: np.ndarray) -> np.ndarray:
    """Tranformiert Weg(Hin+Rückhub) in kontinuierlichen Wert"""
    pos_abs = np.cumsum(np.abs(np.diff(position, prepend=position[0])))
    # pos_rel = pos_abs / pos_abs.max()
    return pos_abs


def get_valid_parts(
    min_force_N: float = 200.0,
    max_force_N: float = 4000.0,
    exclude_operator_errors: bool = True,
    min_id: int = 21,
    max_id: int | None = None,
    material_filter: str | None = None,
    vorbiegen: bool | None = None,
    require_target: bool = True,
) -> pd.DataFrame:
    """Filtert ungültige Bauteile und gibt IDs sowie Metadaten zurück."""
    if min_force_N < 0 or max_force_N <= min_force_N:
        raise ValueError("Kraftgrenzen müssen 0 <= min_force_N < max_force_N erfüllen")
    if vorbiegen not in (None, True, False):
        raise ValueError("vorbiegen muss None, True oder False sein")

    metadata = DAQ.get_parts_metadata()
    material_configs = DAQ.load_yaml_config(
        DAQ.PATH_DB / "Metadaten" / "Entitäten" / "Materialien.yaml"
    )
    discarded: dict[int, list[str]] = {}
    valid_rows: list[dict] = []
    discard_markers = (
        "ausschuss", "discard", "fehlend", "kein material",
        "nicht aufgezeichnet", "nicht valide", "ungültig", "ungueltig",
        "zu weit vorne", "außermittig", "aussermittig",
    )
    vorbiegen_markers = (
        "vorbiegen", "vorbieg", "vorbeug", "vorgebog",
        "vorher schon verbogen", "vorher schon mal verformt",
    )

    operator_errors = {}
    if exclude_operator_errors:
        operator_errors = DAQ.load_yaml_config(
            DAQ.PATH_DB / "Metadaten" / "Entitäten" / "Bedienfehler.yaml"
        )

    for raw_id in sorted(DAQ.get_ids(DAQ.PATH_force_signals), key=int):
        part_id = int(raw_id)
        entry = metadata.get(str(part_id), {})
        reasons: list[str] = []

        if part_id < min_id:
            reasons.append(f"ID < min_id={min_id}")
        if max_id is not None and part_id > max_id:
            reasons.append(f"ID > max_id={max_id}")

        operator_error = str(entry.get("operator_error", "")).strip()
        observation = str(entry.get("observation", "")).strip()
        action = str(entry.get("action", "")).strip()
        meta_text = f"{operator_error} {observation} {action}".lower()
        is_vorbiegen = any(marker in meta_text for marker in vorbiegen_markers)

        if exclude_operator_errors and operator_error not in (
            "", "Kein_Fehler", "Vorgebogenes_Material",
        ):
            reasons.append(f"operator_error={operator_error}")

        explicit_marker_text = f"{observation} {action}".lower()
        if any(marker in explicit_marker_text for marker in discard_markers):
            reasons.append("manuelle Markierung in action/observation")

        material_id = str(entry.get("material", "")).strip()
        material_config = material_configs.get(material_id, {})
        material_name = str(material_config.get("material", material_id)).strip()
        if material_filter is not None:
            needle = material_filter.lower()
            if needle not in material_id.lower() and needle not in material_name.lower():
                reasons.append(f"material_filter={material_filter}")

        if vorbiegen is not None and is_vorbiegen != vorbiegen:
            reasons.append(f"vorbiegen_filter={vorbiegen}")

        qualitaetswinkel = None
        if require_target:
            try:
                qualitaetswinkel = DAQ.Bauteil(part_id).Qualitaetsdaten
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                reasons.append(f"fehlender Qualitaetswinkel: {exc}")
            else:
                if qualitaetswinkel is None:
                    reasons.append("fehlender Qualitaetswinkel")
                else:
                    try:
                        qualitaetswinkel = float(qualitaetswinkel)
                    except (TypeError, ValueError):
                        reasons.append("fehlender Qualitaetswinkel")
                    else:
                        if not np.isfinite(qualitaetswinkel):
                            reasons.append("fehlender Qualitaetswinkel")

        try:
            process_data = DAQ.read_press_data(DAQ.PATH_force_signals, part_id)
            if process_data is None or "Force" not in process_data:
                reasons.append("fehlende Prozessdaten")
            else:
                force = pd.to_numeric(process_data["Force"], errors="coerce")
                force = force[np.isfinite(force)]
                if force.empty:
                    reasons.append("kraftsignal leer oder ungültig")
                else:
                    max_force = float(force.max())
                    if max_force < min_force_N:
                        reasons.append(f"Leerlauf: max(Kraft)={max_force:.2f} N")
                    elif max_force > max_force_N:
                        reasons.append(f"Kraftspitze: max(Kraft)={max_force:.2f} N")
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            reasons.append(f"Lesefehler: {exc}")

        if reasons:
            discarded[part_id] = sorted(set(reasons))
        else:
            valid_rows.append({
                "ID": part_id,
                "operator_error": operator_error,
                "observation": observation,
                "action": action,
                "material": material_name,
                "is_vorbiegen": bool(is_vorbiegen),
                "Qualitaetswinkel": qualitaetswinkel,
            })

    valid_df = pd.DataFrame(valid_rows)
    if not valid_df.empty:
        valid_df = valid_df.sort_values("ID").reset_index(drop=True)

    reason_counts: dict[str, int] = {}
    for reasons in discarded.values():
        for reason in reasons:
            category = reason.split("=", 1)[0].split(": ", 1)[0]
            reason_counts[category] = reason_counts.get(category, 0) + 1

    vorbiegen_count = int(valid_df["is_vorbiegen"].sum()) if not valid_df.empty else 0
    non_vorbiegen_count = len(valid_df) - vorbiegen_count
    print(
        f"{len(valid_df)} gültige IDs "
        f"(is_vorbiegen=True: {vorbiegen_count}; "
        f"is_vorbiegen=False: {non_vorbiegen_count}); "
        f"{len(discarded)} IDs verworfen."
    )
    for reason, count in sorted(reason_counts.items()):
        print(f"- {reason}: {count}")

    return valid_df


def clean_kennwerte(df_kennwerte: pd.DataFrame) -> pd.DataFrame:
    """Bereitet Kennwerte für Modellierung robust auf fehlende Prägewerte vor."""
    if not isinstance(df_kennwerte, pd.DataFrame):
        raise TypeError("df_kennwerte muss ein pandas.DataFrame sein")

    clean = df_kennwerte.copy()

    required = {"F_praegen_max_N", "F_max_N", "W_praegen_mJ",
                "dauer_praegen_s", "u_max_mm", "kontakt_u_mm"}
    missing = sorted(required.difference(clean.columns))
    if missing:
        raise ValueError(f"Fehlende Kennwert-Spalten: {missing}")

    numeric_columns = [
        "F_praegen_max_N",
        "F_max_N",
        "W_praegen_mJ",
        "dauer_praegen_s",
        "u_max_mm",
        "kontakt_u_mm",
    ]
    for column in numeric_columns:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    clean["hat_praegen"] = (
        clean["F_praegen_max_N"].notna()
        | (clean["F_max_N"] > 1500.0)
    ).astype(int)

    for column in ("F_praegen_max_N", "W_praegen_mJ", "dauer_praegen_s"):
        clean[column] = clean[column].fillna(0.0)

    clean = clean.drop(
        columns=["t_praegen_start_s", "u_praegen_start_mm"],
        errors="ignore",
    )
    clean["u_eff_mm"] = clean["u_max_mm"] - clean["kontakt_u_mm"]

    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(axis=0).reset_index(drop=True)
    return clean
