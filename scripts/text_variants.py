"""
text_variants.py — Paraphrase Grammar for Diverse Flood Descriptions
=====================================================================
The original pipeline trained on ONE fixed sentence template, so the model
could only ever emit that template (82-token vocabulary). This module defines
a small paraphrase grammar: several phrasings per fact, randomised sentence
order and optional clause merging. Every phrasing keeps the factual slot
words (bin labels, depth classes, sectors) verbatim, so facts stay verifiable.

The SAME template list is used for three things:
  1. generate_description()  — sample a varied training target for a record.
  2. template_vocabulary_text() — enumerate every word the grammar can emit
     (vocabulary is data-independent: no split leakage).
  3. extract_facts_from_templates() — compile each template into a regex and
     parse facts back out of generated text (used by fact_evaluator).

All text is in the tokenizer's spaced format: lowercase, every token
separated by a single space, punctuation as its own token.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Tuple

from scripts.config import (
    PEAK_Q_BINS, FLOODED_PCT_BINS, VOLUME_BINS, RISING_LIMB_BINS, LAG_TIME_BINS,
    CLASS5_COVERAGE_BINS, CLASS4_COVERAGE_BINS, ROW_DIRECTIONS, COL_DIRECTIONS,
    SEVERITY_LEVELS,
)

# ------------------------------------------------------------------------------
# 1. SLOT VALUE SETS
# ------------------------------------------------------------------------------
DEPTH_PHRASES: Dict[str, str] = {
    # internal class name -> spaced text phrase (the fact word comes first)
    "class1": "shallow ( 0 . 1 – 0 . 5 m )",
    "class2": "moderate ( 0 . 5 – 1 . 0 m )",
    "class3": "deep ( 1 . 0 – 2 . 0 m )",
    "class4": "very deep ( 2 . 0 – 3 . 0 m )",
    "class5": "extreme ( >= 3 . 0 m )",
    "none": "negligible",
}
# Phrase -> evaluator depth name ("very deep", "deep", ...)
DEPTH_PHRASE_TO_NAME: Dict[str, str] = {
    p: (p.split(" (")[0]) for p in DEPTH_PHRASES.values()
}

SLOT_VALUES: Dict[str, List[str]] = {
    "sev": list(SEVERITY_LEVELS),
    "art": ["a", "an"],
    "q": [b[2] for b in PEAK_Q_BINS],
    "vol": [b[2] for b in VOLUME_BINS],
    "rise": [b[2] for b in RISING_LIMB_BINS],
    "lag": [b[2] for b in LAG_TIME_BINS],
    "area": [b[2] for b in FLOODED_PCT_BINS],
    "depth": list(DEPTH_PHRASES.values()),
    "c5": [b[2] for b in CLASS5_COVERAGE_BINS],
    "c4": [b[2] for b in CLASS4_COVERAGE_BINS],
    "row": list(ROW_DIRECTIONS),
    "col": list(COL_DIRECTIONS),
}

# Template placeholder -> fact_evaluator slot name
SLOT_TO_FACT = {
    "sev": "severity", "q": "peak_q_bin", "vol": "volume_tier",
    "rise": "rising_limb_bin", "lag": "lag_time_bin", "area": "area_bin",
    "depth": "dominant_depth", "c5": "class5_tier", "c4": "class4_tier",
}

C5_RANGE = "( >= 3 . 0 m )"
C4_RANGE = "( 2 . 0 – 3 . 0 m )"

# ------------------------------------------------------------------------------
# 2. PHRASINGS  (index 0 of each group = the original canonical template)
# ------------------------------------------------------------------------------
SEVERITY_T = [
    "this is {art} {sev} flood event .",
    "the event is classified as {art} {sev} flood .",
    "overall severity of this flood is {sev} .",
    "this flood is assessed as {sev} in severity .",
    "the flood event is rated {sev} .",
    "{art} {sev} severity flood has been recorded in the basin .",
]

PEAK_Q_T = [
    "the peak river discharge is {q} .",
    "river discharge peaked at {q} levels .",
    "peak discharge in the river was {q} .",
    "the hydrograph shows {q} peak discharge .",
    "the river reached {q} peak discharge .",
]

VOLUME_T = [
    "total flood runoff volume is {vol} .",
    "the event produced {vol} total runoff volume .",
    "runoff volume over the whole event was {vol} .",
    "the volume of flood water carried by the river was {vol} .",
]

# Rising limb + lag time: either one combined sentence or two separate ones.
RISE_LAG_COMBINED_T = [
    "the flood wave exhibits a {rise} rising limb with {lag} lag time .",
    "the hydrograph rises in a {rise} manner and the lag time is {lag} .",
    "water levels rose at a {rise} rate with {lag} lag time to the peak .",
]
RISE_T = [
    "the rising limb of the hydrograph is {rise} .",
    "the flood wave shows a {rise} rise towards the peak .",
    "discharge increased at a {rise} rate .",
]
LAG_T = [
    "the lag time to peak is {lag} .",
    "the catchment shows {lag} lag time .",
    "the peak arrived after {lag} lag time .",
]

AREA_T = [
    "inundation extent across the basin is {area} .",
    "the map shows {area} inundation extent .",
    "spatial flood extent is {area} across the basin .",
    "the extent of flooding in the basin is {area} .",
    "{area} inundation extent is seen across the basin .",
]

DEPTH_T = [
    "the dominant water depth across flooded zones is {depth} .",
    "most flooded zones have {depth} water .",
    "flood water is predominantly {depth} .",
    "the most common depth class is {depth} .",
    "{depth} water dominates the flooded area .",
]

# Hazard / location clauses. Each group lists (template_parts, implied_facts).
# template_parts is a list of sentences (shuffled together with the rest).
HAZARD_C5_T: List[List[str]] = [
    [f"{{c5}} class five extreme depths {C5_RANGE} and {{c4}} class four very deep zones "
     f"{C4_RANGE} are concentrated in the {{row}} {{col}} sector ."],
    [f"the deepest water lies in the {{row}} {{col}} sector with {{c5}} class five extreme depths "
     f"{C5_RANGE} and {{c4}} class four very deep zones {C4_RANGE} ."],
    [f"{{c5}} class five extreme depths {C5_RANGE} are observed .",
     f"{{c4}} class four very deep zones {C4_RANGE} are also present .",
     "these deep zones are concentrated in the {row} {col} sector ."],
]
HAZARD_C4_T: List[List[str]] = [
    [f"{{c4}} class four very deep zones {C4_RANGE} are concentrated in the {{row}} {{col}} sector ."],
    [f"the {{row}} {{col}} sector contains {{c4}} class four very deep zones {C4_RANGE} ."],
    [f"very deep water is mainly located in the {{row}} {{col}} sector where {{c4}} class four zones "
     f"{C4_RANGE} occur ."],
]
HAZARD_MID_T: List[List[str]] = [
    ["moderate to deep inundation is concentrated in the {row} {col} sector ."],
    ["the {row} {col} sector holds most of the moderate to deep water ."],
    ["deeper flooding is mostly found in the {row} {col} sector ."],
]
HAZARD_SHALLOW_T: List[List[str]] = [
    ["shallow inundation ( 0 . 1 – 0 . 5 m ) is concentrated in the {row} {col} sector ."],
    ["most of the shallow water lies in the {row} {col} sector ."],
    ["flooding is mostly shallow and located in the {row} {col} sector ."],
]
# Facts implied (not stated) by each hazard branch — used during extraction.
HAZARD_IMPLIED = {
    "c5": {},
    "c4": {"class5_tier": "negligible"},
    "mid": {"class5_tier": "negligible", "class4_tier": "minimal"},
    "shallow": {"class5_tier": "negligible", "class4_tier": "minimal"},
}
HAZARD_GROUPS = {
    "c5": HAZARD_C5_T, "c4": HAZARD_C4_T, "mid": HAZARD_MID_T, "shallow": HAZARD_SHALLOW_T,
}

CONNECTORS = ["and", "while"]


# ------------------------------------------------------------------------------
# 3. GENERATION
# ------------------------------------------------------------------------------
def _article(word: str) -> str:
    return "an" if word[:1] in "aeiou" else "a"


def build_slot_values(sample: Dict, get_bin) -> Tuple[Dict[str, str], str]:
    """Compute slot fillers + hazard branch for a parsed sample dict."""
    c5_pct = sample.get("img_class5_pct", 0.0)
    c4_pct = sample.get("img_class4_pct", 0.0)
    dominant = sample["img_dominant_class"]
    sev = sample["severity_label"]
    values = {
        "sev": sev,
        "art": _article(sev),
        "q": get_bin(sample["hydro_peak_discharge_cumec"], PEAK_Q_BINS),
        "vol": get_bin(sample["hydro_total_volume_cumec_hr"], VOLUME_BINS),
        "rise": get_bin(sample["hydro_rising_limb_rate"], RISING_LIMB_BINS),
        "lag": get_bin(sample["hydro_time_to_peak_hours"], LAG_TIME_BINS),
        "area": get_bin(sample["img_flooded_pct"], FLOODED_PCT_BINS),
        "depth": DEPTH_PHRASES.get(dominant, dominant),
        "c5": get_bin(c5_pct, CLASS5_COVERAGE_BINS),
        "c4": get_bin(c4_pct, CLASS4_COVERAGE_BINS),
        "row": sample.get("row_dir", "central"),
        "col": sample.get("col_dir", "midstream"),
    }
    if c5_pct >= 0.5:
        branch = "c5"
    elif c4_pct >= 2.0:
        branch = "c4"
    elif dominant in ("class2", "class3"):
        branch = "mid"
    else:
        branch = "shallow"
    return values, branch


def generate_description(values: Dict[str, str], branch: str,
                         rng: Optional[random.Random] = None,
                         canonical: bool = False) -> str:
    """
    Produce one description. canonical=True reproduces the original fixed
    template (first phrasing of each group, original order, no merging).
    """
    pick = (lambda xs: xs[0]) if canonical else (lambda xs: rng.choice(xs))

    sev = pick(SEVERITY_T)
    hydro = [pick(PEAK_Q_T), pick(VOLUME_T)]
    if canonical or rng.random() < 0.5:
        hydro.append(pick(RISE_LAG_COMBINED_T))
    else:
        hydro += [pick(RISE_T), pick(LAG_T)]
    spatial = [pick(AREA_T), pick(DEPTH_T)] + list(pick(HAZARD_GROUPS[branch]))

    if canonical:
        sentences = [sev] + hydro + spatial
    else:
        # Shuffle within groups (hazard sentences stay last & ordered), then order groups
        head, haz = spatial[:2], spatial[2:]
        rng.shuffle(head)
        spatial = head + haz
        rng.shuffle(hydro)
        r = rng.random()
        if r < 0.45:
            sentences = [sev] + hydro + spatial
        elif r < 0.8:
            sentences = [sev] + spatial + hydro
        else:
            sentences = hydro + spatial + [sev]
        # Occasionally merge adjacent sentences with a connector
        merged: List[str] = []
        for s in sentences:
            if merged and rng.random() < 0.2 and merged[-1].endswith(" ."):
                merged[-1] = merged[-1][:-2] + f" {rng.choice(CONNECTORS)} " + s
            else:
                merged.append(s)
        sentences = merged

    text = " ".join(sentences).format(**values)
    return re.sub(r"\s+", " ", text).strip()


def generate_variants(values: Dict[str, str], branch: str, n: int, seed: int) -> List[str]:
    """Return [canonical] + up to n-1 unique random variants (deterministic per seed)."""
    rng = random.Random(seed)
    out = [generate_description(values, branch, canonical=True)]
    seen = set(out)
    attempts = 0
    while len(out) < n and attempts < n * 20:
        attempts += 1
        t = generate_description(values, branch, rng=rng)
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# ------------------------------------------------------------------------------
# 4. VOCABULARY ENUMERATION (data-independent)
# ------------------------------------------------------------------------------
def _all_templates() -> List[Tuple[str, Dict[str, str]]]:
    """Every sentence template with the facts it implies."""
    out: List[Tuple[str, Dict[str, str]]] = []
    for group in (SEVERITY_T, PEAK_Q_T, VOLUME_T, RISE_LAG_COMBINED_T, RISE_T, LAG_T,
                  AREA_T, DEPTH_T):
        out += [(t, {}) for t in group]
    for branch, variants in HAZARD_GROUPS.items():
        for parts in variants:
            out += [(p, HAZARD_IMPLIED[branch]) for p in parts]
    return out


def template_vocabulary_text() -> List[str]:
    """Strings covering every word the grammar can emit (for vocab fitting)."""
    texts = [t for t, _ in _all_templates()] + CONNECTORS
    for vals in SLOT_VALUES.values():
        texts += vals
    # strip placeholders
    return [re.sub(r"\{\w+\}", " ", t) for t in texts]


# ------------------------------------------------------------------------------
# 5. TEMPLATE-BASED FACT EXTRACTION
# ------------------------------------------------------------------------------
def _alt(values: List[str]) -> str:
    vals = sorted(values, key=len, reverse=True)  # "very low" before "low"
    return "|".join(r"\s+".join(re.escape(tok) for tok in v.split()) for v in vals)


def _compile(template: str) -> re.Pattern:
    body = template[:-2] if template.endswith(" .") else template  # allow merged clauses
    parts = []
    for tok in body.split():
        m = re.fullmatch(r"\{(\w+)\}", tok)
        if m:
            name = m.group(1)
            if name == "art":
                parts.append(r"(?:a|an)")
            else:
                parts.append(f"(?P<{name}>{_alt(SLOT_VALUES[name])})")
        else:
            parts.append(re.escape(tok))
    return re.compile(r"(?<![\w])" + r"\s+".join(parts) + r"(?![\w])", re.IGNORECASE)


_COMPILED = [(_compile(t), implied) for t, implied in _all_templates()]


def _norm(v: str) -> str:
    return re.sub(r"\s+", " ", v.strip().lower())


def extract_facts_from_templates(text: str) -> Dict[str, Optional[str]]:
    """
    Parse facts by matching every known phrasing. Explicit statements win over
    branch-implied values; earliest match in the text wins between duplicates.
    """
    found: Dict[str, Tuple[int, str]] = {}
    implied: Dict[str, str] = {}
    row = col = None
    row_pos = None
    for pat, imp in _COMPILED:
        for m in pat.finditer(text):
            for name, val in m.groupdict().items():
                if val is None:
                    continue
                val = _norm(val)
                if name in ("row", "col"):
                    if row_pos is None or m.start() < row_pos:
                        row_pos = m.start()
                        row = _norm(m.group("row"))
                        col = _norm(m.group("col"))
                    continue
                fact = SLOT_TO_FACT[name]
                if name == "depth":
                    val = DEPTH_PHRASE_TO_NAME.get(val, val)
                if fact not in found or m.start() < found[fact][0]:
                    found[fact] = (m.start(), val)
            for k, v in imp.items():
                implied.setdefault(k, v)

    facts: Dict[str, Optional[str]] = {f: None for f in SLOT_TO_FACT.values()}
    facts["spatial_direction"] = f"{row} {col}" if row else None
    for fact, (_, val) in found.items():
        facts[fact] = val
    for k, v in implied.items():
        if facts.get(k) is None:
            facts[k] = v
    return facts
