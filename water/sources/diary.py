"""Diari utente ("Raccolta dati") e questionari ("Descrizione utenza").

I diari diventano etichette per la validazione e per il training supervisionato. Formati
supportati:
  * xlsx del modulo Midori (versione DG con codici D/R/W/L/O/G, versione B a testo libero);
  * CSV di trascrizione (es. diario cartaceo L) con colonne ``data,ora,durata,tipo[,locale]``.
"""

from __future__ import annotations

import datetime as dt
import re
from math import isnan
from pathlib import Path

import pandas as pd
import polars as pl

from water.core.models import HouseholdSurvey

DIARY_SCHEMA: dict[str, pl.DataType] = {
    "device_id": pl.Utf8,
    "start": pl.Datetime("us"),
    "duration_s": pl.Float64,
    "label": pl.Utf8,
    "raw_label": pl.Utf8,
}

DIARY_CODE_MAP = {
    "D": "doccia",
    "R": "rubinetto",
    "W": "wc",
    "L": "lavatrice",
    "O": "lavastoviglie",
    "G": "irrigazione",
    "B": "vasca",
    "BI": "bidet",
}
# l'ordine conta: le parole più specifiche prima ("lav." dopo lavatrice/lavastoviglie)
_DIARY_WORDS = [
    ("lavastoviglie", "lavastoviglie"),
    ("lavatrice", "lavatrice"),
    ("doccia", "doccia"),
    ("vasca", "vasca"),
    ("bidet", "bidet"),
    ("giardino", "irrigazione"),
    ("irrig", "irrigazione"),
    ("pulizia", "rubinetto_prolungato"),
    ("piatti", "rubinetto_prolungato"),
    ("sciacq", "wc"),
    ("wc", "wc"),
    ("lavandino", "rubinetto"),
    ("rubinetto", "rubinetto"),
    ("lav.", "rubinetto"),
]


def parse_label(raw: str) -> list[str]:
    """Converte un'annotazione libera in una o più classi di uso.

    Args:
        raw: Testo del diario (es. ``"WC+lavandino"``, ``"D"``).

    Returns:
        Classi riconosciute, ``["altro"]`` se nessuna.
    """
    raw = str(raw).strip()
    if raw.upper() in DIARY_CODE_MAP:
        return [DIARY_CODE_MAP[raw.upper()]]
    labels = []
    for part in re.split(r"[+/,]", raw.lower()):
        for key, lab in _DIARY_WORDS:
            if key in part:
                labels.append(lab)
                break
    return labels or ["altro"]


def parse_duration_s(raw: object) -> float | None:
    """Interpreta durate tipo ``'10 min'``, ``"8'"`` (minuti), ``'8"'`` (secondi), ``'1h'``.

    Args:
        raw: Valore della cella.

    Returns:
        Durata in secondi (prima quantità indicata) o ``None``.
    """
    if raw is None or (isinstance(raw, float) and isnan(raw)):
        return None
    s = str(raw).strip().lower().replace("’", "'").replace("”", '"')
    m = re.match(r"([\d.,]+)\s*(min|sec|hr|h|s|'|\")?", s)
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    unit = m.group(2) or "min"
    return val * {"min": 60, "'": 60, '"': 1, "s": 1, "sec": 1, "h": 3600, "hr": 3600}[unit]


def _parse_clock(raw: object) -> dt.time | None:
    if isinstance(raw, dt.time):
        return raw
    if isinstance(raw, dt.datetime):
        return raw.time()
    txt = str(raw).strip().replace(",", ".").replace(":", ".")
    try:
        x = float(txt)
    except ValueError:
        return None
    h = int(x)
    m = round((x - h) * 100)
    if m >= 60 or h >= 24:
        return None
    return dt.time(h, m)


def _rows_to_frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=DIARY_SCHEMA).sort("start")


def _load_diary_csv(path: Path, device_id: str | None, year: int) -> pl.DataFrame:
    df = pd.read_csv(path, dtype=str, comment="#")
    out = []
    for r in df.itertuples(index=False):
        d, m = (int(x) for x in str(r.data).split("/")[:2])
        clock = _parse_clock(r.ora)
        if clock is None:
            continue
        for lab in parse_label(r.tipo):
            out.append(
                {
                    "device_id": device_id,
                    "start": dt.datetime.combine(dt.date(year, m, d), clock),
                    "duration_s": parse_duration_s(r.durata),
                    "label": lab,
                    "raw_label": str(r.tipo).strip(),
                }
            )
    return _rows_to_frame(out)


def load_diary(path: Path, device_id: str | None = None, year: int = 2026) -> pl.DataFrame:
    """Legge un diario (xlsx del modulo Midori o CSV di trascrizione).

    Args:
        path: File del diario.
        device_id: Device a cui associare le etichette.
        year: Anno per i CSV con date ``gg/mm``.

    Returns:
        Una riga per etichetta: ``device_id, start, duration_s, label, raw_label``.
        Un'annotazione "WC+lavandino" produce due righe.

    Raises:
        ValueError: Se nell'xlsx manca l'intestazione ``DATA``.
    """
    if path.suffix.lower() == ".csv":
        return _load_diary_csv(path, device_id, year)
    raw = pd.read_excel(path, header=None)
    header_row = None
    for i, row in raw.iterrows():
        if any(str(v).strip().upper() == "DATA" for v in row.values):
            header_row = i
            break
    if header_row is None:
        raise ValueError(f"Intestazione 'DATA' non trovata in {path}")
    out, day = [], None
    for _, r in raw.iloc[header_row + 1 :].iterrows():
        c0, c1, c2, c3 = (list(r.values) + [None] * 4)[:4]
        if isinstance(c0, (dt.datetime, pd.Timestamp)):
            day = pd.Timestamp(c0).date()
        clock = _parse_clock(c1)
        if day is None or clock is None or c3 is None or (isinstance(c3, float) and isnan(c3)):
            continue
        for lab in parse_label(c3):
            out.append(
                {
                    "device_id": device_id,
                    "start": dt.datetime.combine(day, clock),
                    "duration_s": parse_duration_s(c2),
                    "label": lab,
                    "raw_label": str(c3).strip(),
                }
            )
    return _rows_to_frame(out)


# ----------------------------------------------------------------------------- questionario
_SURVEY_ROWS = {
    "TIPO ABITAZIONE": "house_type",
    "SUPERFICIE CASA": "surface",
    "ADULTI": "adults",
    "BAMBINI": "children",
    "ANZIANI": "elderly",
    "NUMERO BAGNI": "bathrooms",
    "TIPO SCARICO WC": "toilet_flush",
    "DOCCIA": "showers",
    "LAVANDINI": "sinks",
    "BIDET": "bidets",
    "VASCA IDROMASSAGGIO": "whirlpools",
    "VASCA": "bathtubs",
    "LAVATRICE": "washing_machines",
    "LAVASTOVIGLIE": "dishwashers",
}
_INT_FIELDS = {
    "adults",
    "children",
    "elderly",
    "bathrooms",
    "showers",
    "sinks",
    "bidets",
    "bathtubs",
    "whirlpools",
    "washing_machines",
    "dishwashers",
}


def _to_int(label: str) -> int:
    m = re.match(r"\d+", label.strip())
    return int(m.group()) if m else 0


def load_survey(path: Path) -> HouseholdSurvey:
    """Legge il questionario "Descrizione utenza" (griglia di caselle 0/1).

    Ogni riga ha l'etichetta in colonna 2 e coppie (casella, opzione) nelle colonne
    4/5, 7/8, 10/11, 13/14, 16/17. Le sezioni "acqua calda" hanno solo la casella in col. 7.

    Args:
        path: File xlsx del questionario.

    Returns:
        Questionario strutturato. Le righe senza alcuna casella spuntata restano ``None``
        (o 0 per gli occupanti); "3 o più" vale 3.
    """
    raw = pd.read_excel(path, header=None)
    values: dict[str, object] = {}
    hot_water: list[str] = []
    in_hot_water = False
    for _, r in raw.iterrows():
        cells = list(r.values) + [None] * 18
        label = str(cells[2]).strip() if isinstance(cells[2], str) else ""
        if not label:
            continue
        up = label.upper()
        if "CALDA SANITARIA" in up or "PRODUCI ACQUA" in up:
            in_hot_water = True
            continue
        if "RISCALDI" in up:
            in_hot_water = False
            continue
        if in_hot_water:
            if cells[7] == 1 or cells[7] == 1.0:
                hot_water.append(label)
            continue
        key = next((v for k, v in _SURVEY_ROWS.items() if up.startswith(k)), None)
        if key is None or key in values:
            continue
        chosen = [str(cells[c + 1]) for c in (4, 7, 10, 13, 16) if cells[c] == 1 or cells[c] == 1.0]
        if not chosen:
            continue
        values[key] = _to_int(chosen[0]) if key in _INT_FIELDS else chosen[0]
    return HouseholdSurvey(hot_water=hot_water, **values)
