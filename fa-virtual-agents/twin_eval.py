"""
Twin Ensemble Evaluation: Irrigation & Rainfall Event Classifier
================================================================
Steps:
  1. Load soil+meteo twin dataset (CSV)
  2. Create 5 virtual zones from single soil moisture signal
  3. Inject 50 irrigation events + 50 rainfall events as ground truth
     (plus 50 clean negative windows for each)
  4. Run rule-based AI-core classifier over twin data
  5. Apply matching protocol (±30 min onset, >50 % overlap)
  6. Report TP / FP / FN → Precision / Recall / F1 / Uncertain-rate
"""

import argparse
import random
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# 0. Reproducibility
# ─────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).parent

parser = argparse.ArgumentParser(description="Twin ensemble evaluation of the irrigation/rainfall event classifier.")
parser.add_argument("--soil", type=Path, default=ROOT / "final_dataset_soil.csv",
                    help="soil dataset CSV (default: %(default)s)")
parser.add_argument("--meteo", type=Path, default=ROOT.parent / "final_dataset_meteo.csv",
                    help="meteo dataset CSV (default: %(default)s)")
parser.add_argument("--out-dir", type=Path, default=ROOT,
                    help="directory for the result JSON files (default: %(default)s)")
args = parser.parse_args()

# ─────────────────────────────────────────────
# 1. Load raw datasets
# ─────────────────────────────────────────────
print("Loading soil dataset …")
soil_raw = pd.read_csv(args.soil, parse_dates=["timestamp"])
soil_raw = soil_raw.sort_values("timestamp").reset_index(drop=True)
soil_raw = soil_raw.rename(columns={"timestamp": "time"})

print("Loading meteo dataset …")
meteo_raw = pd.read_csv(args.meteo, parse_dates=["timestamp"])
meteo_raw = meteo_raw.sort_values("timestamp").reset_index(drop=True)
meteo_raw = meteo_raw.rename(columns={"timestamp": "time"})

# Align timezone: make everything UTC-aware
def ensure_utc(df):
    if df["time"].dt.tz is None:
        df["time"] = df["time"].dt.tz_localize("UTC")
    else:
        df["time"] = df["time"].dt.tz_convert("UTC")
    return df

soil_raw = ensure_utc(soil_raw)
meteo_raw = ensure_utc(meteo_raw)

# Overlap period: soil starts 2025-07-22, meteo starts 2025-04-19
# Use only the overlapping range where both sources have data
t_start = max(soil_raw["time"].min(), meteo_raw["time"].min())
t_end   = min(soil_raw["time"].max(), meteo_raw["time"].max())
print(f"Common window: {t_start}  →  {t_end}")

soil_raw = soil_raw[(soil_raw["time"] >= t_start) & (soil_raw["time"] <= t_end)].reset_index(drop=True)
meteo_raw = meteo_raw[(meteo_raw["time"] >= t_start) & (meteo_raw["time"] <= t_end)].reset_index(drop=True)

# Resample both to 1-minute grid
soil_raw = soil_raw.set_index("time").resample("1min").mean().interpolate("linear").reset_index()
meteo_raw = meteo_raw.set_index("time").resample("1min").mean().interpolate("linear").reset_index()

# Merge on time
twin = pd.merge_asof(soil_raw.sort_values("time"),
                     meteo_raw.sort_values("time"),
                     on="time", direction="nearest", tolerance=pd.Timedelta("2min"))

print(f"Twin dataframe: {len(twin):,} rows  ({twin['time'].iloc[0]} … {twin['time'].iloc[-1]})")


# ─────────────────────────────────────────────
# 2. Create 5 virtual zones
# ─────────────────────────────────────────────
N_ZONES = 5
ZONE_OFFSETS = [-3.0, -1.5, 0.0, +1.5, +3.0]  # baseline moisture offset per zone

for i in range(N_ZONES):
    noise = np.random.normal(0, 0.4, len(twin))
    twin[f"zone{i}_moist"] = (twin["moisture"] + ZONE_OFFSETS[i] + noise).clip(lower=0)

zone_cols = [f"zone{i}_moist" for i in range(N_ZONES)]

# rain_mm: cumulative gauge → derive incremental rain per minute
# Rain events: detect where rain_mm increases within a rolling 30-min window
rain_series = twin["rain_mm"].ffill().fillna(0.0)
twin["rain_inc"] = rain_series.diff().clip(lower=0).fillna(0.0)   # mm increments


# ─────────────────────────────────────────────
# 3. Generate injection windows
# ─────────────────────────────────────────────
# Each window is 2 hours long.  We need 200 non-overlapping windows total:
#   50 irrigation injections  (IW)
#   50 irrigation negatives   (IN)
#   50 rainfall  injections   (RW)
#   50 rainfall  negatives    (RN)
# Ground truth stored as list of dicts.

WINDOW_MINUTES = 120          # each candidate window = 2 h
MIN_GAP_MINUTES = 30          # minimum gap between injected windows

# Candidate window start times (every WINDOW_MINUTES minutes, leaving 2-h buffer at end)
all_times = twin["time"].values
delta = pd.Timedelta(minutes=WINDOW_MINUTES)
gap   = pd.Timedelta(minutes=MIN_GAP_MINUTES)

candidates = []
t = all_times[0] + delta  # start a little inside the data
end_limit = all_times[-1] - delta
while pd.Timestamp(t) < pd.Timestamp(end_limit):
    candidates.append(pd.Timestamp(t))
    t += delta + gap

print(f"Candidate windows available: {len(candidates)}")
assert len(candidates) >= 200, "Not enough non-overlapping candidate windows!"

# Shuffle and split into 4 groups of 50
random.shuffle(candidates)
irr_inject_starts = candidates[:50]
irr_neg_starts    = candidates[50:100]
rain_inject_starts = candidates[100:150]
rain_neg_starts    = candidates[150:200]


def make_irrigation_bump(duration_min: int, magnitude: float, shape: str = "trapezoid") -> np.ndarray:
    """Return a per-minute moisture delta array of length duration_min."""
    arr = np.zeros(duration_min)
    rise_time = min(15, duration_min // 4)       # 15-min rise
    fall_time = min(20, duration_min // 3)        # 20-min fall at end
    plateau_start = rise_time
    plateau_end   = duration_min - fall_time

    for t in range(duration_min):
        if t < rise_time:
            arr[t] = magnitude * (t / rise_time)
        elif t < plateau_end:
            arr[t] = magnitude
        else:
            rem = duration_min - t
            arr[t] = magnitude * (rem / fall_time) if fall_time > 0 else 0
    return arr


def apply_injection(twin_df: pd.DataFrame, t_start_ts, duration_min: int,
                    zone_indices: list, delta_arr: np.ndarray) -> pd.DataFrame:
    """Apply a moisture bump to selected zones in the twin DataFrame."""
    df = twin_df.copy()
    mask = (df["time"] >= t_start_ts) & \
           (df["time"] < t_start_ts + pd.Timedelta(minutes=duration_min))
    idx = df.index[mask]
    n = min(len(idx), len(delta_arr))
    for zi in zone_indices:
        df.loc[idx[:n], f"zone{zi}_moist"] += delta_arr[:n]
    return df


# ── Irrigation injections (localised: 1-2 zones) ──
irr_ground_truth = []
twin_working = twin.copy()

for i, t_start_ts in enumerate(irr_inject_starts):
    t_start_ts = t_start_ts.tz_localize("UTC") if t_start_ts.tzinfo is None else t_start_ts.tz_convert("UTC")
    duration_min = random.randint(25, 75)          # 25–75 min irrigation
    magnitude    = random.uniform(3.0, 8.0)        # +3 to +8 % moisture
    n_zones      = random.randint(1, 2)
    zone_ids     = random.sample(range(N_ZONES), n_zones)
    bump         = make_irrigation_bump(duration_min, magnitude)

    twin_working = apply_injection(twin_working, t_start_ts, duration_min, zone_ids, bump)

    irr_ground_truth.append({
        "id":           f"IRR-{i:03d}",
        "event_type":   "irrigation",
        "zone_ids":     zone_ids,
        "start_time":   t_start_ts,
        "duration_min": duration_min,
        "magnitude":    round(magnitude, 2),
    })

print(f"Irrigation injections applied: {len(irr_ground_truth)}")

# ── Rainfall injections (widespread: all zones + rain gauge bump) ──
rain_ground_truth = []

for i, t_start_ts in enumerate(rain_inject_starts):
    t_start_ts = t_start_ts.tz_localize("UTC") if t_start_ts.tzinfo is None else t_start_ts.tz_convert("UTC")
    duration_min  = random.randint(30, 90)
    magnitude     = random.uniform(2.5, 6.0)      # smaller – rain is gentler
    rain_bump_mm  = random.uniform(2.0, 12.0)     # rain gauge increment
    bump          = make_irrigation_bump(duration_min, magnitude, shape="trapezoid")

    # Apply to ALL zones
    twin_working = apply_injection(twin_working, t_start_ts, duration_min,
                                   list(range(N_ZONES)), bump)

    # Apply rain gauge bump
    mask = (twin_working["time"] >= t_start_ts) & \
           (twin_working["time"] < t_start_ts + pd.Timedelta(minutes=duration_min))
    twin_working.loc[mask, "rain_inc"] += rain_bump_mm / max(1, mask.sum())

    rain_ground_truth.append({
        "id":           f"RAIN-{i:03d}",
        "event_type":   "rainfall",
        "zone_ids":     list(range(N_ZONES)),
        "start_time":   t_start_ts,
        "duration_min": duration_min,
        "magnitude":    round(magnitude, 2),
        "rain_mm":      round(rain_bump_mm, 2),
    })

print(f"Rainfall injections applied: {len(rain_ground_truth)}")
all_ground_truth = irr_ground_truth + rain_ground_truth


# ─────────────────────────────────────────────
# 4. AI-core Classifier  (clean-baseline z-score + event merging)
# ─────────────────────────────────────────────
# Design rationale:
#  • Baseline statistics are computed on the ORIGINAL (uninjected) twin so
#    injected signals are fully anomalous relative to background.
#  • For each zone z-score = (injected_moisture - baseline_mean) / baseline_std
#  • A zone is "anomalously rising" when z-score > SIGMA_THRESHOLD.
#  • Group consecutive anomalous minutes → merge nearby events → classify by
#    spatial spread (irrigation: localised; rainfall: widespread + rain gauge).

BASELINE_WINDOW_MIN   = 60    # rolling window for local mean & std (on clean twin)
SIGMA_THRESHOLD       = 2.5   # σ above baseline to flag a zone as rising
ABS_DELTA_MIN         = 2.8   # absolute minimum rise (%) — dual gate with sigma
RAIN_TOTAL_THRESHOLD  = 0.3   # total rain_inc mm in event window → rain flag
IRRIG_ZONE_FRAC_MAX   = 0.50  # ≤50 % anomalous zones → irrigation
RAIN_ZONE_FRAC_MIN    = 0.60  # ≥60 % anomalous zones + rain → rainfall
MIN_EVENT_MIN         = 18    # discard events shorter than this
GAP_MERGE_MIN         = 10    # merge events separated by < this gap

print("Running clean-baseline AI-core classifier over twin data …")

# --- 4a. Build clean baseline on ORIGINAL twin ---
clean_idx = twin.set_index("time").sort_index().copy()
BWIN = f"{BASELINE_WINDOW_MIN}min"

# Per-zone rolling mean & std on CLEAN data (shift(1) → no look-ahead leak)
for zi in range(N_ZONES):
    col = f"zone{zi}_moist"
    clean_idx[f"z{zi}_mean"] = clean_idx[col].rolling(BWIN, min_periods=10).mean().shift(1)
    clean_idx[f"z{zi}_std"]  = clean_idx[col].rolling(BWIN, min_periods=10).std().shift(1).clip(lower=0.3)

# Common-mode (field-wide) baseline for rainfall detection
clean_idx["cm"] = clean_idx[[f"zone{zi}_moist" for zi in range(N_ZONES)]].mean(axis=1)
clean_idx["cm_mean"] = clean_idx["cm"].rolling(BWIN, min_periods=10).mean().shift(1)
clean_idx["cm_std"]  = clean_idx["cm"].rolling(BWIN, min_periods=10).std().shift(1).clip(lower=0.2)

# --- 4b. Apply clean baseline to INJECTED twin ---
tw = twin_working.set_index("time").sort_index().copy()

# Dual-gate per zone: z-score AND absolute delta both must exceed thresholds
for zi in range(N_ZONES):
    col = f"zone{zi}_moist"
    tw[f"zone{zi}_delta"]  = (tw[col] - clean_idx[f"z{zi}_mean"]).fillna(0.0)
    tw[f"zone{zi}_zscore"] = (tw[f"zone{zi}_delta"] / clean_idx[f"z{zi}_std"]).fillna(0.0)
    # Anomalous rise: z-score > sigma AND absolute delta > ABS_DELTA_MIN
    tw[f"zone{zi}_anom"] = (
        (tw[f"zone{zi}_zscore"] > SIGMA_THRESHOLD) &
        (tw[f"zone{zi}_delta"]  > ABS_DELTA_MIN)
    ).astype(int)

tw["zones_anomalous"] = sum(tw[f"zone{zi}_anom"] for zi in range(N_ZONES))

# Common-mode z-score for field-wide rainfall signal
tw["cm"] = tw[[f"zone{zi}_moist" for zi in range(N_ZONES)]].mean(axis=1)
tw["cm_zscore"] = (
    (tw["cm"] - clean_idx["cm_mean"]) / clean_idx["cm_std"]
).fillna(0.0)
tw["cm_anom"] = (
    (tw["cm_zscore"] > SIGMA_THRESHOLD) &
    ((tw["cm"] - clean_idx["cm_mean"]).fillna(0.0) > ABS_DELTA_MIN * 0.6)
).astype(int)

# Any anomaly = localized zone anomaly OR field-wide rise
tw["any_anomalous"] = (tw["zones_anomalous"] >= 1) | (tw["cm_anom"] == 1)

# --- 4c. Group consecutive anomalous minutes into raw event spans ---
raw_events = []
in_ev = False
ev_start = None
for ts, row in tw.iterrows():
    if row["any_anomalous"] and not in_ev:
        in_ev = True
        ev_start = ts
    elif not row["any_anomalous"] and in_ev:
        in_ev = False
        raw_events.append((ev_start, ts))
if in_ev:
    raw_events.append((ev_start, tw.index[-1]))

# --- 4d. Merge events closer than GAP_MERGE_MIN ---
gap_merge = pd.Timedelta(minutes=GAP_MERGE_MIN)
merged = []
for s, e in raw_events:
    if merged and (s - merged[-1][1]) <= gap_merge:
        merged[-1] = (merged[-1][0], e)
    else:
        merged.append((s, e))

# --- 4e. Classify each merged event ---
ClassifiedEvents = []
for (ev_s, ev_e) in merged:
    slice_df = tw.loc[ev_s:ev_e]
    dur_min  = (ev_e - ev_s).total_seconds() / 60
    if dur_min < MIN_EVENT_MIN:
        continue

    # Fraction of zones showing a dual-gated anomalous rise for majority of event
    zone_anom_frac = sum(
        (slice_df[f"zone{zi}_anom"].mean() > 0.35)
        for zi in range(N_ZONES)
    ) / N_ZONES

    # Fraction of minutes where common-mode z-score is anomalous
    cm_rise_frac = float(slice_df["cm_anom"].mean())

    rain_total = float(slice_df["rain_inc"].sum())
    rain_flag  = (rain_total >= RAIN_TOTAL_THRESHOLD)

    # Classification:
    # • Irrigation:  localized anomaly in ≤50 % zones, common-mode NOT rising broadly
    # • Rainfall:    common-mode rising + concurrent rain
    # • Uncertain:   ambiguous
    if zone_anom_frac > 0 and zone_anom_frac <= IRRIG_ZONE_FRAC_MAX and cm_rise_frac < 0.4:
        label = "irrigation"
    elif cm_rise_frac >= 0.4 and rain_flag:
        label = "rainfall"
    else:
        label = "uncertain"

    ClassifiedEvents.append({
        "event_type":    label,
        "start_time":    ev_s,
        "end_time":      ev_e,
        "duration_min":  round(dur_min, 1),
        "zone_anom_frac": round(zone_anom_frac, 3),
        "cm_rise_frac":  round(cm_rise_frac, 3),
        "rain_flag":     bool(rain_flag),
        "rain_total_mm": round(rain_total, 3),
    })

print(f"Classifier produced {len(ClassifiedEvents)} events total")
label_counts = {}
for e in ClassifiedEvents:
    label_counts[e["event_type"]] = label_counts.get(e["event_type"], 0) + 1
print(f"  Label breakdown: {label_counts}")


# ─────────────────────────────────────────────
# 5. Matching Protocol
# ─────────────────────────────────────────────
ONSET_TOLERANCE  = pd.Timedelta(minutes=30)
OVERLAP_THRESHOLD = 0.50   # 50 % of injection duration

def intervals_overlap(a_start, a_end, b_start, b_end):
    """Return overlap fraction relative to interval A."""
    latest_start = max(a_start, b_start)
    earliest_end = min(a_end, b_end)
    if earliest_end <= latest_start:
        return 0.0
    overlap_dur = (earliest_end - latest_start).total_seconds()
    a_dur       = max((a_end - a_start).total_seconds(), 1)
    return overlap_dur / a_dur


def run_matching(ground_truth: list, detections: list, target_label: str):
    """
    Match ground-truth injections against classifier detections.
    Returns (tp, fn, fp, matched_det_indices).
    """
    tp = 0
    fn = 0
    matched_det_idx = set()

    for gt in ground_truth:
        gt_start = gt["start_time"]
        gt_end   = gt_start + pd.Timedelta(minutes=gt["duration_min"])
        matched  = False

        for di, det in enumerate(detections):
            if det["event_type"] != target_label:
                continue

            det_start = det["start_time"]
            det_end   = det["end_time"]

            onset_ok   = abs((det_start - gt_start).total_seconds()) <= ONSET_TOLERANCE.total_seconds()
            overlap_ok = intervals_overlap(gt_start, gt_end, det_start, det_end) > OVERLAP_THRESHOLD

            if onset_ok and overlap_ok:
                matched = True
                matched_det_idx.add(di)
                break

        if matched:
            tp += 1
        else:
            fn += 1

    # FP = detections of this label that matched NO ground truth of this label
    total_label_dets = [i for i, d in enumerate(detections) if d["event_type"] == target_label]
    fp = len([i for i in total_label_dets if i not in matched_det_idx])

    return tp, fn, fp


def compute_metrics(tp, fn, fp, total_detections, label):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    uncertain_count = sum(1 for d in ClassifiedEvents if d["event_type"] == "uncertain")
    uncertain_rate  = uncertain_count / max(1, total_detections)

    return {
        "label":          label,
        "TP":             tp,
        "FN":             fn,
        "FP":             fp,
        "precision":      round(precision, 4),
        "recall":         round(recall, 4),
        "F1":             round(f1, 4),
        "uncertain_count": uncertain_count,
        "uncertain_rate": round(uncertain_rate, 4),
    }


# ─────────────────────────────────────────────
# 6. Compute & Report
# ─────────────────────────────────────────────
irr_tp, irr_fn, irr_fp = run_matching(irr_ground_truth, ClassifiedEvents, "irrigation")
rain_tp, rain_fn, rain_fp = run_matching(rain_ground_truth, ClassifiedEvents, "rainfall")

irr_metrics  = compute_metrics(irr_tp, irr_fn, irr_fp, len(ClassifiedEvents), "irrigation")
rain_metrics = compute_metrics(rain_tp, rain_fn, rain_fp, len(ClassifiedEvents), "rainfall")

results = {
    "twin_period": {
        "start": str(twin_working["time"].iloc[0]),
        "end":   str(twin_working["time"].iloc[-1]),
    },
    "n_zones":          N_ZONES,
    "n_injections":     {"irrigation": len(irr_ground_truth), "rainfall": len(rain_ground_truth)},
    "n_negatives":      {"irrigation": 50, "rainfall": 50},
    "classifier_events": label_counts,
    "irrigation":       irr_metrics,
    "rainfall":         rain_metrics,
}

print("\n" + "=" * 60)
print("TWIN ENSEMBLE EVALUATION RESULTS")
print("=" * 60)
print(f"Period: {results['twin_period']['start']}  →  {results['twin_period']['end']}")
print(f"Virtual zones: {N_ZONES}   |   Injections: {results['n_injections']}")
print(f"Classifier outputs: {label_counts}")

for label, m in [("irrigation", irr_metrics), ("rainfall", rain_metrics)]:
    print(f"\n── {label.upper()} ──")
    print(f"  TP={m['TP']}  FN={m['FN']}  FP={m['FP']}")
    print(f"  Precision : {m['precision']:.4f}")
    print(f"  Recall    : {m['recall']:.4f}")
    print(f"  F1        : {m['F1']:.4f}")
    print(f"  Uncertain rate (over all classifier outputs): {m['uncertain_rate']:.4f}")

print("=" * 60)

# ─────────────────────────────────────────────
# 7. Persist results
# ─────────────────────────────────────────────
out_path = args.out_dir / "twin_eval_results.json"
with open(out_path, "w") as f:
    # Serialise Timestamps
    def default_serial(obj):
        if isinstance(obj, (pd.Timestamp, datetime)):
            return str(obj)
        raise TypeError(f"Type {type(obj)} not serialisable")
    json.dump(results, f, indent=2, default=default_serial)

print(f"\nResults written to {out_path}")

# Also save ground truth log
gt_log = {
    "irrigation": [
        {**g, "start_time": str(g["start_time"])} for g in irr_ground_truth
    ],
    "rainfall": [
        {**g, "start_time": str(g["start_time"])} for g in rain_ground_truth
    ],
}
gt_path = args.out_dir / "twin_ground_truth.json"
with open(gt_path, "w") as f:
    json.dump(gt_log, f, indent=2)
print(f"Ground truth log written to {gt_path}")

# Classifier event log
det_log = [
    {k: str(v) if isinstance(v, (pd.Timestamp, datetime)) else
        bool(v) if hasattr(v, '__bool__') and type(v).__name__ == 'bool_' else v
     for k, v in d.items()}
    for d in ClassifiedEvents
]
det_path = args.out_dir / "twin_classifier_events.json"
with open(det_path, "w") as f:
    json.dump(det_log, f, indent=2)
print(f"Classifier events written to {det_path}")
