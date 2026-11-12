"""
generate_notes.py — Structured 5-Pattern "User Notes" for Adyar Flood Plans
=============================================================================
Reads data/manifest.csv and the flood maps (BTP_FLOOD_DATA) and generates
consistent, actionable domain advisory notes formatted in 5 distinct patterns:
  1. Reach Alert & Advisory Action
  2. River Overflow & Floodplain Direction
  3. Critical Infrastructure at Risk
  4. Flood Spreading Risk & Fringe Monitoring
  5. Emergency Helplines & Response Teams

All tokens are spaced lowercase (matching the Flood SLM tokenizer grammar).
Outputs:
  - user_notes/yearX/planY.txt (one file per plan listed in data/manifest.csv)
  - user_notes/extra_corpus.txt (synthetic corpus for BPE tokenizer training)

Usage:
  python user_notes/generate_notes.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "manifest.csv"

# ------------------------------------------------------------------------------
# Map Geometry & Zones
# ------------------------------------------------------------------------------
CROP_Y, CROP_X = (500, 1600), (380, 2700)
COLOURS = {1: (0, 128, 0), 2: (0, 255, 255), 3: (0, 0, 255), 4: (128, 0, 128), 5: (255, 0, 0)}
GRID = 16

ZONES = {
    "upstream": {
        "cols": (0, 6),
        "infra": ("the chembarambakkam surplus channel", "the anakaputhur causeway"),
    },
    "midstream": {
        "cols": (6, 10),
        "infra": ("the chennai airport runway extension", "the kathipara junction approaches"),
    },
    "downstream coastal": {
        "cols": (10, 16),
        "infra": ("the maraimalai adigal bridge", "the kotturpuram mrts station"),
    },
}

ALERT_ACTIONS = {
    "red": "immediate evacuation of low-lying areas is advised",
    "orange": "be prepared to evacuate to higher ground at short notice",
    "yellow": "stay alert and monitor local water levels closely",
}

SPREAD_ADVICE = {
    "high": "water is rising fast and low-lying roads are submerged",
    "moderate": "monitor shallow fringes and drainage channels closely",
    "low": "the flood crest has passed and water levels are stabilizing",
}


# ------------------------------------------------------------------------------
# 5 Canonical Advisory Patterns
# ------------------------------------------------------------------------------


def format_5pattern_note(
    severity: str,
    reach: str,
    bank: str,
    spread: str,
) -> str:
    """
    Constructs the canonical 5-pattern advisory text in spaced lowercase tokens:
      Pattern 1: Reach Alert & Advisory Action
      Pattern 2: River Overflow & Floodplain Direction
      Pattern 3: Critical Infrastructure at Risk
      Pattern 4: Flood Spreading Risk & Fringe Monitoring
      Pattern 5: Emergency Helplines & Response Teams
    """
    # 1. Alert Level
    if severity in ("severe", "extreme"):
        alert = "red"
    elif severity == "high":
        alert = "orange"
    else:
        alert = "yellow"
    p1 = f"{alert} alert is active across the {reach} sector ; {ALERT_ACTIONS[alert]} ."

    # 2. Overflow Direction
    p2 = f"the river is spilling primarily across the {bank} floodplain in the {reach} reach ."

    # 3. Critical Infrastructure
    infra1, infra2 = ZONES.get(reach, ZONES["midstream"])["infra"]
    p3 = f"critical infrastructure at risk includes {infra1} and {infra2} ."

    # 4. Spreading Risk
    p4 = f"chance of further flood spreading is {spread} ; {SPREAD_ADVICE[spread]} ."

    # 5. Emergency Helplines
    p5 = "emergency response teams are deployed ; contact district disaster control room at 1077 or rescue services at 101 ."

    return f"{p1} {p2} {p3} {p4} {p5}"


def build_real_notes(overwrite: bool) -> int:
    """Generates structured notes for every plan in the manifest."""
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    written = 0

    for r in rows:
        y, p = int(r["year"]), int(r["plan"])
        out = NOTES_DIR / f"year{y}" / f"plan{p}.txt"
        if out.exists() and not overwrite:
            continue

        # Extract spatial direction and reach
        haz_dir = r.get("severe_hazard_direction", "central midstream").lower()
        if "upstream" in haz_dir or "western" in haz_dir:
            reach = "upstream"
        elif "downstream" in haz_dir or "eastern" in haz_dir or "coastal" in haz_dir:
            reach = "downstream coastal"
        else:
            reach = "midstream"

        # Determine bank
        if "north" in haz_dir:
            bank = "northern"
        elif "south" in haz_dir:
            bank = "southern"
        else:
            bank = "northern"

        # Determine spread risk
        flooded_pct = float(r.get("img_flooded_pct", 0.0))
        sev = r["severity_label"].lower()
        if flooded_pct >= 8.0 or sev in ("severe", "extreme"):
            spread = "high"
        elif flooded_pct >= 4.0 or sev == "high":
            spread = "moderate"
        else:
            spread = "low"

        note_text = format_5pattern_note(sev, reach, bank, spread)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(note_text + "\n", encoding="utf-8")
        written += 1

    return written


def build_extra_corpus(n: int = 3000, seed: int = 42) -> None:
    """Generates diverse synthetic combinations of the 5 patterns for BPE tokenizer training."""
    rng = random.Random(seed)
    reaches = ["upstream", "midstream", "downstream coastal"]
    banks = ["northern", "southern"]
    severities = ["low", "moderate", "high", "severe", "extreme"]
    spreads = ["low", "moderate", "high"]

    lines = []
    for _ in range(n):
        s = rng.choice(severities)
        r = rng.choice(reaches)
        b = rng.choice(banks)
        sp = rng.choice(spreads)
        lines.append(format_5pattern_note(s, r, b, sp))

    (NOTES_DIR / "extra_corpus.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="Replace existing note files")
    ap.add_argument("--corpus_size", type=int, default=3000)
    args = ap.parse_args()

    n = build_real_notes(args.overwrite)
    print(f"Generated {n} plan notes under {NOTES_DIR}")
    build_extra_corpus(args.corpus_size)
    print(f"Generated tokenizer corpus: {NOTES_DIR / 'extra_corpus.txt'}")

