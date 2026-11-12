"""
build_manifest.py  —  Flood-Description SLM Manifest Builder
=============================================================
Reads:
  1. BTP_FLOOD_DATA/year{Y}/plan{P}/plan{P}.{jpeg,csv}
       — flood-depth colour-coded maps + hourly discharge hydrographs.
         Every year{Y}/plan{P} folder present is picked up (plans 1–10 are the
         original scenarios; plan11+ are the additional interpolated samples,
         see BTP_FLOOD_DATA/new_samples_mapping.csv).
  2. Inputs_graphs.xlsx            — fallback for plans 1–10 only (10 sheets,
                                     one per year) if a plan CSV is missing

Produces:
  data/manifest.csv               — The master manifest linking every sample
  data/manifest.jsonl              — Same data in JSONL (one JSON obj per line)

Each row contains:
  - image path
  - year / plan identifiers
  - hydrograph summary features (peak Q, volume, duration, base flow, …)
  - image-derived pixel class percentages (5 depth classes)
  - a severity label  (low / moderate / high / severe / extreme)
  - a rich natural-language flood description (the SLM training target)
"""

import os, json, csv, sys, datetime
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
try:
    from PIL import Image
except ImportError:
    Image = None

from scripts.prepare_dataset import process_flood_map, compute_spatial_direction

# ---------------------------------------------------------------------------
# Try to use openpyxl for Excel reading
# ---------------------------------------------------------------------------
try:
    import openpyxl
except ImportError:
    openpyxl = None

# ===================================================================
# 0.  PATHS
# ===================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FLOOD_DATA_DIR = PROJECT_ROOT / "BTP_FLOOD_DATA"
IMAGES_DIR   = FLOOD_DATA_DIR 
EXCEL_PATH   = PROJECT_ROOT / "Inputs_graphs.xlsx"
DATA_DIR     = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# ===================================================================
# 1.  WATER-DEPTH CLASS DEFINITIONS  (from classes.jpg & user spec)
# ===================================================================
# Water-depth classes:
#   White (unflooded / negligible): depth < 0.1 m
#   Class 1 (Green):                0.1 ≤ d < 0.5 m
#   Class 2 (Cyan):                 0.5 ≤ d < 1.0 m
#   Class 3 (Blue):                 1.0 ≤ d < 2.0 m
#   Class 4 (Purple):               2.0 ≤ d < 3.0 m
#   Class 5 (Red):                  d ≥ 3.0 m
#
# The RGB centroids cover pixels after JPEG compression.
CLASS_DEFS = {
    "class1": {"range": "0.1 ≤ d < 0.5 m", "colour": "Green",  "rgb_lo": ( 0, 100,  0), "rgb_hi": ( 80, 200,  80)},
    "class2": {"range": "0.5 ≤ d < 1.0 m", "colour": "Cyan",   "rgb_lo": ( 0, 180, 180), "rgb_hi": (130, 255, 255)},
    "class3": {"range": "1.0 ≤ d < 2.0 m", "colour": "Blue",   "rgb_lo": ( 0,   0, 140), "rgb_hi": ( 80,  80, 255)},
    "class4": {"range": "2.0 ≤ d < 3.0 m", "colour": "Purple", "rgb_lo": (100,  0,  80), "rgb_hi": (180,  50, 180)},
    "class5": {"range": "d ≥ 3.0 m",       "colour": "Red",    "rgb_lo": (180,  0,   0), "rgb_hi": (255,  80,  80)},
}

# Actual reference colours (taken from typical flood map pixels)
# We use nearest-colour assignment: for every non-white pixel,
# classify it to the closest reference colour.
REFERENCE_COLOURS = {
    "class1": np.array([  0, 128,   0], dtype=np.float32),   # Green
    "class2": np.array([  0, 255, 255], dtype=np.float32),   # Cyan
    "class3": np.array([  0,   0, 255], dtype=np.float32),   # Blue
    "class4": np.array([128,   0, 128], dtype=np.float32),   # Purple
    "class5": np.array([255,   0,   0], dtype=np.float32),   # Red
}

def classify_image(image_path: str) -> dict:
    """
    Open a flood-map JPEG, classify every non-white pixel into one of
    5 depth classes, and return a dict of percentages + raw counts.
    """
    img = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32)
    H, W, _ = img.shape
    total_pixels = H * W

    # White / near-white mask: depth < 0.1 m (unflooded / negligible water depth)
    brightness = img.mean(axis=2)
    white_mask = brightness > 240       # pixels with avg brightness > 240

    # Non-white (flooded) pixels: depth ≥ 0.1 m
    flooded_mask = ~white_mask
    flooded_pixels = img[flooded_mask]  # shape (N, 3)
    n_flooded = len(flooded_pixels)

    if n_flooded == 0:
        return {
            "total_pixels": int(total_pixels),
            "flooded_pixels": 0,
            "flooded_pct": 0.0,
            "class1_pct": 0.0, "class2_pct": 0.0, "class3_pct": 0.0,
            "class4_pct": 0.0, "class5_pct": 0.0,
            "dominant_class": "none",
        }

    # Compute distance from each flooded pixel to each reference colour
    ref_names = list(REFERENCE_COLOURS.keys())
    ref_array = np.stack([REFERENCE_COLOURS[k] for k in ref_names])  # (5, 3)

    # Batched distance computation
    # flooded_pixels: (N, 3)  ref_array: (5, 3)
    dists = np.linalg.norm(
        flooded_pixels[:, None, :] - ref_array[None, :, :], axis=2
    )  # (N, 5)
    labels = np.argmin(dists, axis=1)  # (N,) — index into ref_names

    counts = {}
    pcts = {}
    for i, name in enumerate(ref_names):
        c = int((labels == i).sum())
        counts[name] = c
        pcts[f"{name}_pct"] = round(100.0 * c / n_flooded, 2)

    dominant = ref_names[max(range(len(ref_names)), key=lambda i: counts[ref_names[i]])]

    return {
        "total_pixels": int(total_pixels),
        "flooded_pixels": int(n_flooded),
        "flooded_pct": round(100.0 * n_flooded / total_pixels, 2),
        **pcts,
        "dominant_class": dominant,
        **{f"{k}_count": v for k, v in counts.items()},
    }


# ===================================================================
# 2.  HYDROGRAPH FEATURE EXTRACTION
# ===================================================================
SHEET_NAME_MAP = {
    1: "Year 1", 2: "Year 2", 3: "year 3", 4: "year 4", 5: "year 5",
    6: "year 6", 7: "year 7", 8: "year 8", 9: "year 9", 10: "year 10",
}

# Map from sheet header to canonical station name
STATION_YEARS = {
    1: ("Thiruneermalai / Discharge", 1976),
    2: ("Thiruneermalai", 1985),
    3: ("Thiruneermalai", 1991),
    4: ("Thiruneermalai", 1996),
    5: ("Thiruneermalai", 2005),
    6: ("Thiruneermalai", 2008),
    7: ("Thiruneermalai", 2015),
    8: ("Thiruneermalai", "Cumec"),
    9: ("Thiruneermalai", 2023),
    10: ("Adhanur", 1985),
}


def extract_hydrograph_features(wb, year_idx: int, plan_idx: int) -> dict:
    """
    Extract summary features from a single plan's discharge hydrograph.

    Returns: dict with keys like peak_discharge_cumec, total_volume_cumec_hr,
             duration_hours, base_flow_cumec, time_to_peak_hours,
             discharge_multiplier, mean_discharge_cumec, etc.
    """
    sheet_name = SHEET_NAME_MAP[year_idx]
    ws = wb[sheet_name]

    # --- Determine column index for this plan ---
    # Column C (index 3) = plan1 ... Column L (index 12) = plan10
    col_idx = 2 + plan_idx  # plan1 -> col 3, plan10 -> col 12

    # --- Read multiplier from row 2 ---
    multiplier = ws.cell(row=2, column=col_idx).value
    if multiplier is None:
        multiplier = 1.0
    multiplier = float(multiplier)

    # --- Read station info from header ---
    station_header = ws.cell(row=1, column=2).value or "Unknown"

    # --- Read the base discharge (column B) to get original year's data ---
    base_discharge_col = 2  # Column B

    # --- Read time series data (starts at row 4) ---
    times = []
    discharges = []
    base_discharges = []

    for row_idx in range(4, ws.max_row + 1):
        t_val = ws.cell(row=row_idx, column=1).value
        q_val = ws.cell(row=row_idx, column=col_idx).value
        b_val = ws.cell(row=row_idx, column=base_discharge_col).value

        if t_val is None and q_val is None:
            continue  # skip empty rows

        if q_val is not None:
            try:
                q = float(q_val)
            except (ValueError, TypeError):
                continue
            discharges.append(q)

            # Parse time
            if isinstance(t_val, datetime.time):
                hours = t_val.hour + t_val.minute / 60.0
            elif isinstance(t_val, (int, float)):
                hours = float(t_val)
            else:
                hours = len(times)  # fallback
            times.append(hours)

            # Base discharge
            if b_val is not None:
                try:
                    base_discharges.append(float(b_val))
                except (ValueError, TypeError):
                    pass

    if not discharges:
        return {"error": f"No discharge data for year{year_idx}/plan{plan_idx}"}

    discharges = np.array(discharges, dtype=np.float64)
    times_arr = np.array(times, dtype=np.float64)

    # Handle time wrapping (if times go 22,23,0,1,2...)
    # Compute cumulative hours from first timestep
    dt = np.diff(times_arr)
    dt[dt < 0] += 24  # handle midnight wrap
    cum_hours = np.concatenate([[0], np.cumsum(dt)])
    total_duration = float(cum_hours[-1])

    peak_q = float(discharges.max())
    peak_idx = int(discharges.argmax())
    time_to_peak = float(cum_hours[peak_idx])
    base_flow = float(discharges.min())
    mean_q = float(discharges.mean())

    # Approximate volume (trapezoidal integration, cumec·hr)
    if len(cum_hours) > 1:
        volume = float(np.trapezoid(discharges, cum_hours))
    else:
        volume = 0.0

    # Rising limb rate (cumec/hr)
    if time_to_peak > 0:
        rising_rate = (peak_q - discharges[0]) / time_to_peak
    else:
        rising_rate = 0.0

    # Recession limb rate
    if peak_idx < len(discharges) - 1 and (cum_hours[-1] - cum_hours[peak_idx]) > 0:
        recession_rate = (peak_q - discharges[-1]) / (cum_hours[-1] - cum_hours[peak_idx])
    else:
        recession_rate = 0.0

    return {
        "station": station_header,
        "discharge_multiplier": multiplier,
        "peak_discharge_cumec": round(peak_q, 2),
        "mean_discharge_cumec": round(mean_q, 2),
        "base_flow_cumec": round(base_flow, 2),
        "total_volume_cumec_hr": round(volume, 2),
        "duration_hours": round(total_duration, 1),
        "time_to_peak_hours": round(time_to_peak, 1),
        "rising_limb_rate_cumec_per_hr": round(rising_rate, 2),
        "recession_rate_cumec_per_hr": round(recession_rate, 2),
        "n_timesteps": len(discharges),
        "discharge_values": [round(float(q), 2) for q in discharges],
        "time_hours": [round(float(t), 2) for t in cum_hours],
    }


def discover_plans(year_idx: int) -> list:
    """Sorted plan numbers that have a folder under BTP_FLOOD_DATA/year{Y}/."""
    year_dir = FLOOD_DATA_DIR / f"year{year_idx}"
    if not year_dir.is_dir():
        return []
    return sorted(
        int(p.name[4:]) for p in year_dir.iterdir()
        if p.is_dir() and p.name.startswith("plan") and p.name[4:].isdigit()
    )


def discover_years() -> list:
    """Sorted year numbers that have a folder under BTP_FLOOD_DATA/."""
    if not FLOOD_DATA_DIR.is_dir():
        return list(range(1, 11))
    return sorted(
        int(p.name[4:]) for p in FLOOD_DATA_DIR.iterdir()
        if p.is_dir() and p.name.startswith("year") and p.name[4:].isdigit()
    )


_BASELINE_CACHE: dict = {}


def _baseline_discharge_sum(year_idx: int) -> float:
    """Sum of the year's plan1 (unscaled baseline) discharge series."""
    if year_idx not in _BASELINE_CACHE:
        total = 0.0
        base_csv = FLOOD_DATA_DIR / f"year{year_idx}" / "plan1" / "plan1.csv"
        if base_csv.exists():
            with open(base_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        total += float(row.get("Discharge"))
                    except (TypeError, ValueError):
                        pass
        _BASELINE_CACHE[year_idx] = total
    return _BASELINE_CACHE[year_idx]


def extract_hydrograph_from_csv(csv_path: Path, year_idx: int, plan_idx: int) -> dict:
    """
    Extract summary features from a plan's discharge hydrograph CSV (Time, Discharge)
    located in BTP_FLOOD_DATA/year{Y}/plan{P}/plan{P}.csv.
    """
    times = []
    discharges = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            t_val = row.get("Time")
            q_val = row.get("Discharge")
            if q_val is None:
                continue
            try:
                q = float(q_val)
            except (ValueError, TypeError):
                continue
            discharges.append(q)

            if t_val and ":" in str(t_val):
                parts = str(t_val).split(":")
                hours = float(parts[0]) + float(parts[1]) / 60.0
            elif t_val is not None:
                try:
                    hours = float(t_val)
                except (ValueError, TypeError):
                    hours = float(idx)
            else:
                hours = float(idx)
            times.append(hours)

    if not discharges:
        return {"error": f"No discharge data in {csv_path}"}

    discharges = np.array(discharges, dtype=np.float64)
    times_arr = np.array(times, dtype=np.float64)

    dt = np.diff(times_arr)
    dt[dt < 0] += 24  # handle midnight wrap
    cum_hours = np.concatenate([[0], np.cumsum(dt)])
    total_duration = float(cum_hours[-1])

    peak_q = float(discharges.max())
    peak_idx = int(discharges.argmax())
    time_to_peak = float(cum_hours[peak_idx])
    base_flow = float(discharges.min())
    mean_q = float(discharges.mean())

    if len(cum_hours) > 1:
        volume = float(np.trapezoid(discharges, cum_hours)) if hasattr(np, "trapezoid") else float(np.trapz(discharges, cum_hours))
    else:
        volume = 0.0

    if time_to_peak > 0:
        rising_rate = (peak_q - discharges[0]) / time_to_peak
    else:
        rising_rate = 0.0

    if peak_idx < len(discharges) - 1 and (cum_hours[-1] - cum_hours[peak_idx]) > 0:
        recession_rate = (peak_q - discharges[-1]) / (cum_hours[-1] - cum_hours[peak_idx])
    else:
        recession_rate = 0.0

    station_header, _ = STATION_YEARS.get(year_idx, ("Thiruneermalai", 1976))
    # Scaling factor relative to the year's baseline (plan1) hydrograph, measured
    # from the data so it is correct for every plan, including plan11+.
    baseline_sum = _baseline_discharge_sum(year_idx)
    if baseline_sum > 0:
        multiplier = round(float(discharges.sum()) / baseline_sum, 2)
    else:
        multiplier = 1.0

    return {
        "station": station_header,
        "discharge_multiplier": multiplier,
        "peak_discharge_cumec": round(peak_q, 2),
        "mean_discharge_cumec": round(mean_q, 2),
        "base_flow_cumec": round(base_flow, 2),
        "total_volume_cumec_hr": round(volume, 2),
        "duration_hours": round(total_duration, 1),
        "time_to_peak_hours": round(time_to_peak, 1),
        "rising_limb_rate_cumec_per_hr": round(rising_rate, 2),
        "recession_rate_cumec_per_hr": round(recession_rate, 2),
        "n_timesteps": len(discharges),
        "discharge_values": [round(float(q), 2) for q in discharges],
        "time_hours": [round(float(t), 2) for t in cum_hours],
    }


# ===================================================================
# 3.  SEVERITY CLASSIFICATION
# ===================================================================
def classify_severity(peak_q: float, flooded_pct: float, class5_pct: float,
                      class4_pct: float, class3_pct: float) -> str:
    """
    Assign a severity label based on combined hydrograph + image metrics.
    Uses a composite score approach.
    """
    # Normalise each metric to [0, 1] range (approximate)
    q_score = min(peak_q / 4000.0, 1.0)         # 4000 cumec ≈ max observed
    flood_score = min(flooded_pct / 30.0, 1.0)    # 30% flooded ≈ very severe
    deep_score = min((class5_pct + class4_pct) / 50.0, 1.0)  # deep water fraction

    composite = 0.4 * q_score + 0.3 * flood_score + 0.3 * deep_score

    if composite < 0.15:
        return "low"
    elif composite < 0.30:
        return "moderate"
    elif composite < 0.50:
        return "high"
    elif composite < 0.70:
        return "severe"
    else:
        return "extreme"


# ===================================================================
# 4.  NATURAL LANGUAGE DESCRIPTION GENERATOR
# ===================================================================
def generate_description(year: int, plan: int, hydro: dict, img_stats: dict,
                         severity: str) -> str:
    """
    Generate a rich, natural-language flood description that combines
    hydrograph data with image analysis.  This is the SLM training target.
    """
    station = hydro.get("station", "Unknown station")
    multiplier = hydro.get("discharge_multiplier", 1.0)
    peak_q = hydro.get("peak_discharge_cumec", 0)
    mean_q = hydro.get("mean_discharge_cumec", 0)
    base_q = hydro.get("base_flow_cumec", 0)
    volume = hydro.get("total_volume_cumec_hr", 0)
    duration = hydro.get("duration_hours", 0)
    ttp = hydro.get("time_to_peak_hours", 0)
    rising = hydro.get("rising_limb_rate_cumec_per_hr", 0)
    recession = hydro.get("recession_rate_cumec_per_hr", 0)

    flooded_pct = img_stats.get("flooded_pct", 0)
    c1 = img_stats.get("class1_pct", 0)
    c2 = img_stats.get("class2_pct", 0)
    c3 = img_stats.get("class3_pct", 0)
    c4 = img_stats.get("class4_pct", 0)
    c5 = img_stats.get("class5_pct", 0)
    dominant = img_stats.get("dominant_class", "unknown")

    # Map dominant class to depth description
    depth_desc = {
        "class1": "shallow (0.1–0.5 m)",
        "class2": "moderate (0.5–1.0 m)",
        "class3": "deep (1.0–2.0 m)",
        "class4": "very deep (2.0–3.0 m)",
        "class5": "extremely deep (≥ 3.0 m)",
    }

    severity_adj = {
        "low": "minor",
        "moderate": "moderate",
        "high": "significant",
        "severe": "severe",
        "extreme": "catastrophic",
    }

    # Build the description
    desc_parts = []

    # Opening statement
    desc_parts.append(
        f"This is a {severity_adj.get(severity, severity)} flood scenario "
        f"(Year {year}, Plan {plan}) based on discharge data from {station}."
    )

    # Hydrograph description
    if multiplier != 1.0:
        desc_parts.append(
            f"The hydrograph is scaled by a factor of {multiplier:.2f}× relative to "
            f"the observed baseline discharge."
        )

    desc_parts.append(
        f"The peak discharge reaches {peak_q:.1f} cumec with a mean flow of "
        f"{mean_q:.1f} cumec and a base flow of {base_q:.1f} cumec."
    )
    desc_parts.append(
        f"The flood event spans approximately {duration:.0f} hours with the peak "
        f"occurring at {ttp:.1f} hours from the start."
    )

    if rising > 0:
        desc_parts.append(
            f"The rising limb rate is {rising:.1f} cumec/hr"
            + (f" and the recession rate is {recession:.1f} cumec/hr." if recession > 0 else ".")
        )

    desc_parts.append(
        f"The total flood volume is approximately {volume:.0f} cumec·hr."
    )

    # Image analysis description
    desc_parts.append(
        f"The flood inundation map shows that {flooded_pct:.1f}% of the total area "
        f"is inundated with water depth ≥ 0.1 m, while {100.0 - flooded_pct:.1f}% "
        f"remains unflooded or within negligible depth (< 0.1 m, white)."
    )

    # Describe class distribution
    class_parts = []
    if c1 > 5:
        class_parts.append(f"{c1:.1f}% shallow flooding (0.1–0.5 m, green)")
    if c2 > 5:
        class_parts.append(f"{c2:.1f}% moderate depth (0.5–1.0 m, cyan)")
    if c3 > 5:
        class_parts.append(f"{c3:.1f}% deep flooding (1.0–2.0 m, blue)")
    if c4 > 5:
        class_parts.append(f"{c4:.1f}% very deep flooding (2.0–3.0 m, purple)")
    if c5 > 5:
        class_parts.append(f"{c5:.1f}% extremely deep flooding (≥ 3.0 m, red)")

    if class_parts:
        desc_parts.append(
            "The water depth distribution across the flooded area is: " +
            "; ".join(class_parts) + "."
        )

    desc_parts.append(
        f"The dominant water depth class is {depth_desc.get(dominant, dominant)}, "
        f"indicating that most of the flooding in this scenario involves "
        f"{depth_desc.get(dominant, 'unknown')} water levels."
    )

    # Severity conclusion
    if severity in ("severe", "extreme"):
        desc_parts.append(
            f"Overall, this represents a {severity} flood event with substantial "
            f"deep-water inundation that would pose significant danger to life and "
            f"infrastructure."
        )
    elif severity == "high":
        desc_parts.append(
            f"This is a {severity}-severity flood with notable inundation extent, "
            f"requiring evacuation of low-lying areas."
        )
    elif severity == "moderate":
        desc_parts.append(
            f"This moderate flood event shows limited deep-water areas but still "
            f"warrants flood warnings for riverside communities."
        )
    else:
        desc_parts.append(
            f"This is a low-severity event with minimal inundation, mostly confined "
            f"to the immediate river channel and low-lying banks."
        )

    return " ".join(desc_parts)


# ===================================================================
# 5.  MAIN  — Build the Manifest
# ===================================================================
def main():
    print("=" * 70)
    print("  Flood-Description SLM — Manifest Builder")
    print("=" * 70)

    # Load workbook if present
    wb = None
    if EXCEL_PATH.exists():
        try:
            print(f"\n📂 Loading Excel workbook: {EXCEL_PATH}")
            wb = openpyxl.load_workbook(str(EXCEL_PATH), data_only=True)
            print(f"   Sheets found: {wb.sheetnames}")
        except Exception as e:
            print(f"   Note: Could not load Excel workbook ({e}), using BTP_FLOOD_DATA CSVs.")
            wb = None
    else:
        print(f"\n📂 Excel file not found ({EXCEL_PATH}). Using BTP_FLOOD_DATA hydrograph CSVs directly.")

    all_records = []

    for year_idx in discover_years():
        plan_ids = discover_plans(year_idx) or list(range(1, 11))
        for plan_idx in plan_ids:
            sample_id = f"year{year_idx}_plan{plan_idx}"
            
            # Candidate paths for the flood map
            candidates = [
                FLOOD_DATA_DIR / f"year{year_idx}" / f"plan{plan_idx}" / f"plan{plan_idx}.jpeg",
                FLOOD_DATA_DIR / f"year{year_idx}" / f"plan{plan_idx}.jpeg",
                PROJECT_ROOT / "BTP_FLOOD_DATA" / f"year{year_idx}" / f"plan{plan_idx}" / f"plan{plan_idx}.jpeg",
                PROJECT_ROOT / "images" / f"year{year_idx}" / f"plan{plan_idx}.jpeg",
            ]
            image_abs = None
            for cand in candidates:
                if cand.exists():
                    image_abs = cand
                    break

            if image_abs is None:
                print(f"  ⚠ MISSING flood map: year {year_idx}, plan {plan_idx}")
                continue

            image_rel = str(image_abs.relative_to(PROJECT_ROOT)).replace("\\", "/")

            # --- Extract hydrograph features ---
            csv_path = FLOOD_DATA_DIR / f"year{year_idx}" / f"plan{plan_idx}" / f"plan{plan_idx}.csv"
            if csv_path.exists():
                hydro = extract_hydrograph_from_csv(csv_path, year_idx, plan_idx)
            elif wb is not None and plan_idx <= 10:  # workbook only holds plans 1–10
                hydro = extract_hydrograph_features(wb, year_idx, plan_idx)
            else:
                print(f"  ⚠ MISSING hydrograph data: year {year_idx}, plan {plan_idx}")
                continue

            if "error" in hydro:
                print(f"  ⚠ {hydro['error']}")
                continue

            # --- Classify image pixels ---
            print(f"  🖼  Analysing {image_rel} …", end="")
            img_stats = classify_image(str(image_abs))
            print(f"  flooded={img_stats['flooded_pct']:.1f}%  dominant={img_stats['dominant_class']}")

            # --- Severity label ---
            severity = classify_severity(
                hydro["peak_discharge_cumec"],
                img_stats["flooded_pct"],
                img_stats.get("class5_pct", 0),
                img_stats.get("class4_pct", 0),
                img_stats.get("class3_pct", 0),
            )

            # --- Generate description ---
            description = generate_description(
                year_idx, plan_idx, hydro, img_stats, severity
            )

            # --- Spatial Direction & Patch Counts from 16x16 Grid ---
            gtok, gden = process_flood_map(image_abs, grid_size=(16, 16))
            row_dir, col_dir, c5_count, c4_count = compute_spatial_direction(gtok, gden)
            severe_hazard_dir = f"{row_dir} {col_dir}"

            # --- Assemble record ---
            record = {
                "sample_id": sample_id,
                "image_path": image_rel,
                "year": year_idx,
                "plan": plan_idx,
                "severity_label": severity,
                # Hydrograph features
                **{f"hydro_{k}": v for k, v in hydro.items()},
                # Image features
                **{f"img_{k}": v for k, v in img_stats.items()},
                # Spatial Direction & Severe Hazard Patches (16x16 grid)
                "severe_hazard_direction": severe_hazard_dir,
                "class5_patch_count": c5_count,
                "class4_patch_count": c4_count,
                # Description (SLM target)
                "description": description,
            }
            all_records.append(record)

    # ---------------------------------------------------------------
    # Write CSV
    # ---------------------------------------------------------------
    csv_path = DATA_DIR / "manifest.csv"
    if all_records:
        fieldnames = list(all_records[0].keys())
        csv_records = []
        for r in all_records:
            row_dict = {}
            for k, v in r.items():
                if isinstance(v, (list, dict)):
                    row_dict[k] = json.dumps(v)
                else:
                    row_dict[k] = v
            csv_records.append(row_dict)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_records)
        print(f"\n✅ CSV manifest written: {csv_path}  ({len(all_records)} samples)")

    # ---------------------------------------------------------------
    # Write JSONL
    # ---------------------------------------------------------------
    jsonl_path = DATA_DIR / "manifest.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"✅ JSONL manifest written: {jsonl_path}  ({len(all_records)} samples)")

    # ---------------------------------------------------------------
    # Also copy manifest.csv to project root for convenience
    # ---------------------------------------------------------------
    root_csv = PROJECT_ROOT / "manifest.csv"
    with open(root_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_records)
    print(f"✅ Root manifest copy: {root_csv}")

    # ---------------------------------------------------------------
    # Write dedicated wide-format discharge timeseries CSV
    # (Each row = one plan/sample, with all continuous hourly discharge values)
    # ---------------------------------------------------------------
    ts_csv_path = DATA_DIR / "discharge_timeseries.csv"
    max_steps = max(len(r.get("hydro_discharge_values", [])) for r in all_records)
    ts_fieldnames = [
        "sample_id", "year", "plan", "hydro_station", "hydro_discharge_multiplier",
        "hydro_peak_discharge_cumec", "hydro_duration_hours", "hydro_n_timesteps"
    ] + [f"q_t{i}h" for i in range(max_steps)]

    ts_rows = []
    for r in all_records:
        row = {
            "sample_id": r["sample_id"],
            "year": r["year"],
            "plan": r["plan"],
            "hydro_station": r.get("hydro_station", ""),
            "hydro_discharge_multiplier": r.get("hydro_discharge_multiplier", 1.0),
            "hydro_peak_discharge_cumec": r.get("hydro_peak_discharge_cumec", 0),
            "hydro_duration_hours": r.get("hydro_duration_hours", 0),
            "hydro_n_timesteps": r.get("hydro_n_timesteps", 0),
        }
        q_vals = r.get("hydro_discharge_values", [])
        for i in range(max_steps):
            row[f"q_t{i}h"] = q_vals[i] if i < len(q_vals) else ""
        ts_rows.append(row)

    with open(ts_csv_path, "w", newline="", encoding="utf-8") as f:
        ts_writer = csv.DictWriter(f, fieldnames=ts_fieldnames)
        ts_writer.writeheader()
        ts_writer.writerows(ts_rows)
    print(f"✅ Wide-format discharge timeseries CSV written: {ts_csv_path}")

    root_ts_csv = PROJECT_ROOT / "discharge_timeseries.csv"
    with open(root_ts_csv, "w", newline="", encoding="utf-8") as f:
        ts_writer = csv.DictWriter(f, fieldnames=ts_fieldnames)
        ts_writer.writeheader()
        ts_writer.writerows(ts_rows)
    print(f"✅ Root discharge timeseries copy: {root_ts_csv}")

    # ---------------------------------------------------------------
    # Print summary statistics
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Total samples:  {len(all_records)}")

    severity_counts = {}
    for r in all_records:
        s = r["severity_label"]
        severity_counts[s] = severity_counts.get(s, 0) + 1
    print(f"  Severity distribution:")
    for s in ["low", "moderate", "high", "severe", "extreme"]:
        print(f"    {s:>10s}: {severity_counts.get(s, 0)}")

    avg_flooded = np.mean([r["img_flooded_pct"] for r in all_records])
    avg_peak = np.mean([r["hydro_peak_discharge_cumec"] for r in all_records])
    print(f"  Avg flooded area: {avg_flooded:.1f}%")
    print(f"  Avg peak discharge: {avg_peak:.1f} cumec")

    # Print a sample description
    print("\n" + "-" * 70)
    print("  SAMPLE DESCRIPTION (first record):")
    print("-" * 70)
    print(all_records[0]["description"])
    print("-" * 70)

    return all_records


if __name__ == "__main__":
    main()
