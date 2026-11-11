"""
generate_notes.py — Per-plan "user notes" for the Adyar flood maps
===================================================================
Independent of the scripts/ package. Reads data/manifest.csv and each plan's
flood-depth map (BTP_FLOOD_DATA/yearX/planY/planY.jpeg) and writes one free-text
note per plan to:

    user_notes/yearX/planY.txt

Each note is a randomised mix of insights computed from THAT plan's map and
hydrograph: which bank the river overflows towards, red/orange/yellow alerts for
named localities in each reach, safe directions, emergency helplines, physical
infrastructure at risk, the most dangerous part of the basin and the chance of
further spreading. The notes are model INPUT (context); facts are still evaluated
separately. Users can edit or replace any note file by hand.

It also writes user_notes/extra_corpus.txt — thousands of synthetic notes built
from randomly sampled (not real) statistics. It is only used to train the
subword tokenizer so the vocabulary covers flood language broadly.

Usage (from project root):
    python user_notes/generate_notes.py               # all 100 notes + corpus
    python user_notes/generate_notes.py --overwrite   # replace existing notes
"""

from __future__ import annotations

import argparse
import csv

import random
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "manifest.csv"

# ------------------------------------------------------------------------------
# Map geometry (same crop & colour legend as the project maps)
# ------------------------------------------------------------------------------
CROP_Y, CROP_X = (500, 1600), (380, 2700)
COLOURS = {1: (0, 128, 0), 2: (0, 255, 255), 3: (0, 0, 255), 4: (128, 0, 128), 5: (255, 0, 0)}
GRID = 16

# Reach of the Adyar covered by each column band of the 16x16 grid.
# The map runs from the upstream south-west (left) to the coast (right).
# Edit these lists if your study area mapping differs.
ZONES = {
    "upstream": {
        "cols": (0, 6),
        "places": ["Thiruneermalai", "Anakaputhur", "Kundrathur", "Pammal", "Pozhichalur",
                   "Tharapakkam", "Gerugambakkam", "Varadarajapuram", "Mudichur"],
        "infra": ["the Chembarambakkam surplus channel", "the Kundrathur main road",
                  "the Anakaputhur causeway", "low-lying residential layouts near Pammal",
                  "the Pozhichalur bridge", "local water treatment and pumping units"],
    },
    "midstream": {
        "cols": (6, 10),
        "places": ["Manapakkam", "Nandambakkam", "Ramapuram", "Jafferkhanpet",
                   "Meenambakkam", "St. Thomas Mount", "Alandur", "Kolapakkam"],
        "infra": ["the Chennai airport runway extension over the river",
                  "the Kathipara junction approaches", "the Inner Ring Road",
                  "Mount-Poonamallee Road", "the Nandambakkam trade centre area",
                  "metro rail viaduct piers near Alandur"],
    },
    "downstream coastal": {
        "cols": (10, 16),
        "places": ["Saidapet", "Kotturpuram", "Adyar", "Foreshore Estate", "Srinivasapuram",
                   "Besant Nagar", "Gandhi Nagar", "Raja Annamalaipuram", "the Adyar estuary"],
        "infra": ["the Maraimalai Adigal bridge at Saidapet", "the Kotturpuram bridge",
                  "the Thiru Vi Ka bridge at Adyar", "Kotturpuram MRTS station",
                  "Saidapet railway station", "Anna Salai near Saidapet",
                  "fishing hamlets and boats at Srinivasapuram",
                  "storm water drain outfalls to the sea"],
    },
}

HELPLINES = [
    ("national emergency number", "112"),
    ("Tamil Nadu State Emergency Operation Centre", "1070"),
    ("District Disaster Control Room", "1077"),
    ("Greater Chennai Corporation helpline", "1913"),
    ("ambulance service", "108"),
    ("fire and rescue services", "101"),
]

ALERT_MEANING = {
    "red": ["immediate evacuation of low-lying streets is advised",
            "residents should move to relief camps or upper floors now",
            "do not attempt to cross flooded roads or bridges"],
    "orange": ["be prepared to evacuate at short notice",
               "move vehicles, documents and valuables to higher ground",
               "avoid travel along the river banks"],
    "yellow": ["stay alert and follow official updates",
               "keep emergency kits ready",
               "monitor water levels in nearby canals and drains"],
}

GENERAL_LINES = [
    "Avoid touching electric poles and fallen wires in waterlogged streets.",
    "Drinking water should be boiled until supply lines are checked.",
    "Relief camps have been opened in nearby schools and community halls.",
    "Sandbags are being placed along the weakest embankments.",
    "Storm water drains are choked in several streets and need clearing.",
    "Fishermen are advised not to venture into the sea near the river mouth.",
    "Elderly residents and children should be shifted first.",
    "Power supply may be switched off in submerged pockets as a safety measure.",
    "Do not drive through underpasses that are under water.",
    "Keep mobile phones charged and save the helpline numbers.",
]


# ------------------------------------------------------------------------------
# Image statistics
# ------------------------------------------------------------------------------
def map_grid(path: Path) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    crop = img[CROP_Y[0]:CROP_Y[1], CROP_X[0]:CROP_X[1]]
    white = crop.mean(axis=2) > 240
    cls = np.zeros(crop.shape[:2], dtype=np.int64)
    keys = np.array(list(COLOURS))
    ref = np.array([COLOURS[k] for k in keys], dtype=np.float32)
    px = crop[~white]
    if len(px):
        cls[~white] = keys[np.argmin(((px[:, None, :] - ref[None]) ** 2).sum(-1), axis=1)]
    H, W = cls.shape
    ch, cw = H // GRID, W // GRID
    g = np.zeros((GRID, GRID), dtype=np.int64)
    for i in range(GRID):
        for j in range(GRID):
            g[i, j] = cls[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].max()
    return g


def zone_stats(g: np.ndarray) -> Dict[str, Dict]:
    out = {}
    for name, z in ZONES.items():
        sub = g[:, z["cols"][0]:z["cols"][1]]
        score = float((sub == 5).sum() + 0.6 * (sub == 4).sum() + 0.3 * (sub == 3).sum())
        # Overflow side: flooded cells above vs below the deep-channel line
        deep_rows = np.where(sub >= 4)[0]
        line = deep_rows.mean() if len(deep_rows) else sub.shape[0] / 2
        rows = np.where(sub >= 1)[0]
        north = int((rows < line - 0.5).sum())
        south = int((rows > line + 0.5).sum())
        flooded = int((sub >= 1).sum())
        shallow = int(((sub == 1) | (sub == 2)).sum())
        out[name] = {"score": score, "north": north, "south": south,
                     "flooded": flooded, "shallow_frac": shallow / max(flooded, 1)}
    return out


# ------------------------------------------------------------------------------
# Note writing
# ------------------------------------------------------------------------------
def _alert_for(rank: float, severity: str) -> str:
    level = "red" if rank >= 0.7 else "orange" if rank >= 0.35 else "yellow"
    if severity == "moderate" and level == "red":
        level = "orange"
    if severity == "severe" and level == "yellow":
        level = "orange"
    return level


def write_note(info: Dict, rng: random.Random) -> str:
    """info: severity, zones{name:{alert,north,south,shallow_frac,score}}, hydro numbers."""
    zones = info["zones"]
    worst = max(zones, key=lambda z: zones[z]["rank"])
    calmest = min(zones, key=lambda z: zones[z]["rank"])
    pieces: Dict[str, List[str]] = {}

    # 1. Alerts per reach
    lines = []
    for name in rng.sample(list(zones), k=len(zones)):
        a = zones[name]["alert"]
        places = rng.sample(ZONES[name]["places"], k=rng.randint(1, 2))
        where = " and ".join(places)
        lines.append(rng.choice([
            f"{a.capitalize()} alert for {where} in the {name} reach; {rng.choice(ALERT_MEANING[a])}.",
            f"{where} ({name} stretch) is under {a} alert, so {rng.choice(ALERT_MEANING[a])}.",
            f"Authorities have issued {'an' if a == 'orange' else 'a'} {a} alert for {where}.",
        ]))
    pieces["alerts"] = lines

    # 2. Overflow direction
    z = zones[worst]
    bank = "northern" if z["north"] > z["south"] else "southern"
    pieces["overflow"] = [rng.choice([
        f"The river is spilling mainly over its {bank} bank in the {worst} reach.",
        f"Overflow is spreading towards the {bank} side of the channel around "
        f"{rng.choice(ZONES[worst]['places'])}.",
        f"Most of the spill from the main channel moves to the {bank} floodplain in the {worst} section.",
    ])]

    # 3. Safe directions
    safe_bank = "southern" if bank == "northern" else "northern"
    pieces["safe"] = [rng.choice([
        f"Residents should move away from the river towards the {safe_bank} side and higher ground.",
        f"The {calmest} reach around {rng.choice(ZONES[calmest]['places'])} is comparatively safer for temporary shelter.",
        f"Safe routes lead away from the {bank} bank; avoid roads running parallel to the river.",
    ])]

    # 4. Helplines
    hl = rng.sample(HELPLINES, k=rng.randint(2, 4))
    pieces["helpline"] = [rng.choice([
        "Emergency helplines: " + ", ".join(f"{n} {num}" for n, num in hl) + ".",
        "For rescue call " + " or ".join(f"{num} ({n})" for n, num in hl) + ".",
    ])]

    # 5. Infrastructure impact
    items = rng.sample(ZONES[worst]["infra"], k=rng.randint(1, 2))
    pieces["infra"] = [rng.choice([
        f"Physical infrastructure at risk includes {' and '.join(items)}.",
        f"Expect damage or closure at {' and '.join(items)}.",
        f"Inspection teams should check {' and '.join(items)} once the water recedes.",
    ])]

    # 6. Danger zone
    pieces["danger"] = [rng.choice([
        f"The most dangerous part of the basin is the {worst} reach near "
        f"{rng.choice(ZONES[worst]['places'])}.",
        f"Deep fast-flowing water makes the {worst} section the highest danger zone.",
    ])]

    # 7. Spreading chance
    spread = info["spread"]
    pieces["spread"] = [rng.choice([
        f"Chance of further spreading is {spread}.",
        f"Flood water has a {spread} chance of spreading into new streets in the next few hours.",
        f"Spreading risk: {spread}, " + ("water is still rising fast." if spread == "high"
                                          else "the flood wave is slowing down." if spread == "low"
                                          else "watch the shallow fringes closely."),
    ])]

    # 8. Timing (numbers allowed in notes)
    pieces["timing"] = [rng.choice([
        f"The flood wave took about {info['ttp']:.0f} hours to peak and lasted around {info['dur']:.0f} hours.",
        f"Peak flow of roughly {info['peak']:.0f} cubic metres per second was recorded.",
        f"About {info['flooded']:.1f} percent of the mapped area is under water.",
    ])]

    pieces["general"] = [rng.choice(GENERAL_LINES)]

    keys = ["alerts", "overflow", "safe", "helpline", "infra", "danger", "spread", "timing", "general"]
    chosen = rng.sample(keys, k=rng.randint(4, 7))
    if rng.random() < 0.6 and "alerts" in chosen:      # alerts usually lead
        chosen.remove("alerts")
        chosen.insert(0, "alerts")
    else:
        rng.shuffle(chosen)
    sentences: List[str] = []
    for k in chosen:
        part = pieces[k]
        if k == "alerts":
            part = part[: rng.randint(1, len(part))]
        sentences += part
    return " ".join(sentences)


def spread_level(shallow_frac: float, rise: float) -> str:
    s = shallow_frac + rise / 75.0
    return "high" if s >= 1.0 else "moderate" if s >= 0.6 else "low"


# ------------------------------------------------------------------------------
def build_real_notes(overwrite: bool, seed: int) -> int:
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    stats = []
    for r in rows:
        y, p = int(r["year"]), int(r["plan"])
        img = ROOT / "BTP_FLOOD_DATA" / f"year{y}" / f"plan{p}" / f"plan{p}.jpeg"
        stats.append(zone_stats(map_grid(img)))
        print(f"  analysed year{y}/plan{p}", end="\r")
    print()
    # Rank each reach against its own distribution across all plans
    ranks = {z: sorted(s[z]["score"] for s in stats) for z in ZONES}
    written = 0
    for r, zs in zip(rows, stats):
        y, p = int(r["year"]), int(r["plan"])
        out = NOTES_DIR / f"year{y}" / f"plan{p}.txt"
        if out.exists() and not overwrite:
            continue
        sev = r["severity_label"]
        for z in zs:
            zs[z]["rank"] = float(np.searchsorted(ranks[z], zs[z]["score"])) / len(ranks[z])
            zs[z]["alert"] = _alert_for(zs[z]["rank"], sev)
        mean_shallow = float(np.mean([zs[z]["shallow_frac"] for z in zs]))
        info = {
            "severity": sev, "zones": zs,
            "spread": spread_level(mean_shallow, float(r["hydro_rising_limb_rate_cumec_per_hr"])),
            "ttp": float(r["hydro_time_to_peak_hours"]), "dur": float(r["hydro_duration_hours"]),
            "peak": float(r["hydro_peak_discharge_cumec"]), "flooded": float(r["img_flooded_pct"]),
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(write_note(info, random.Random(seed + y * 1000 + p)) + "\n", encoding="utf-8")
        written += 1
    return written


def build_extra_corpus(n: int, seed: int) -> None:
    """Synthetic notes from random statistics — tokenizer training text only."""
    rng = random.Random(seed)
    lines = []
    for _ in range(n):
        zs = {}
        for z in ZONES:
            rank = rng.random()
            zs[z] = {"rank": rank, "north": rng.randint(0, 20), "south": rng.randint(0, 20),
                     "shallow_frac": rng.random(), "score": rank}
        sev = rng.choice(["low", "moderate", "high", "severe", "extreme"])
        for z in zs:
            zs[z]["alert"] = _alert_for(zs[z]["rank"], sev)
        info = {"severity": sev, "zones": zs, "spread": rng.choice(["low", "moderate", "high"]),
                "ttp": rng.uniform(20, 120), "dur": rng.uniform(48, 240),
                "peak": rng.uniform(100, 5000), "flooded": rng.uniform(0.5, 20)}
        lines.append(write_note(info, rng))
    lines += GENERAL_LINES
    (NOTES_DIR / "extra_corpus.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="Replace existing note files")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--corpus_size", type=int, default=3000)
    a = ap.parse_args()
    n = build_real_notes(a.overwrite, a.seed)
    print(f"Wrote {n} plan notes under {NOTES_DIR}")
    build_extra_corpus(a.corpus_size, a.seed + 1)
    print(f"Wrote tokenizer corpus: {NOTES_DIR / 'extra_corpus.txt'}")
