"""Haulage Optimization Engine v8.0 — corrected fuel model (E4 tire, verified weights).

Build intent:
- Forensic Sync: align MODEL_FEATURE_COLUMNS with DB forensic column names
- Dynamic Safety: updated calculate_tkph() using Michelin Real Site TKPH formula (Qm × Vm × K1 × K2)
- Coupled Simulator: JITSimulator with model-aware get_coupled_adjustments()
- Forensic Mapping: apply_forensic_mapping() for direct DB column sync
- HANDSHAKE PROTOCOL: perform_forensic_handshake() for BASELINE/FORENSIC alignment

Changes from v5.05:
- Corrected empty_weight to 72.080t (HD785-7 verified tare)
- Corrected TKPH formula per Michelin specification (Qm × Vm × K1 × K2)
- Added 10% overload factor for Qm calculation
- Added K1 coefficient lookup table for cycle length
- Added K2 coefficient formula for ambient temperature (48°C)
- Updated speed bounds for F7 gear range (5-65 km/h)
- Updated default empty return speed to 29 km/h (optimal per PDF)
- Updated min_cycle_time to use 29 km/h optimal speed
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import optuna
import ot
import pandas as pd


MODEL_FEATURE_COLUMNS = [
    "payload",
    "speed",
    "empty_wait_time",
    "wait_time",
    "unload_time",
    "empty_haul_time",
    "load_time",
    "cycle_time",
    "shovel_id",
    "arrival_rate_tph",
    "service_rate_tph",
    "spot_hour",
    "queue_length",
    "queue_growth",
    "Shovel_Leakage_Mins",
    "Truck_Laxity_Mins",
    "sync_ratio",
    # ADD NEW KINETIC COLUMNS
    "empty_speed_max",
    "efficiency_gap_percent",
    "theoretical_time_min"
]

OPTIMIZATION_PARAMETERS = [
    "payload",
    "speed",
    "idle_time",
    "wait_time",
    "unload_time",
    "empty_haul_time",
    "load_time",
]

BOTTLENECK_FEATURE_CANDIDATES = [
    "payload",
    "speed",
    "idle_time",
    "wait_time",
    "unload_time",
    "empty_haul_time",
    "load_time",
    "cycle_time",
    "queue_length",
    "queue_growth",
    "arrival_rate_tph",
    "service_rate_tph",
    "Shovel_Leakage_Mins",
    "Truck_Laxity_Mins",
    "sync_ratio",
    "markov_critical_prob",
]

ELASTIC_LEVERS = [
    "payload",
    "empty_haul_speed",
    "load_time",
    "wait_time",
    "empty_wait_time",
]


# --- BUILD 5.13 HANDSHAKE PROTOCOL ---
# v6.03 KINETIC FORENSIC ALIGNMENT
EXPECTED_PHYSICS = ['payload', 'cycle_time', 'total_cycle_time', 'theoretical_time_min']


def perform_forensic_handshake(
    df: pd.DataFrame, model_features: List[str], intent: str = "BASELINE"
) -> pd.DataFrame:
    """
    Surgically aligns DB to Model while validating against user Intent.
    
    Args:
        df: Input DataFrame from database
        model_features: List of feature names from trained model (model.feature_names_in_)
        intent: User's optimization intent ("BASELINE" or "FORENSIC")
    
    Returns:
        DataFrame with columns aligned to model's expected sequence
    
    Logic:
        1. Check Model Structure: Detect if model is FORENSIC (no physics columns)
        2. Validate Intent vs Structure: Warn if mismatch
        3. Fill/Validate: Fill missing physics with 0.0, raise on critical missing
    """
    df = df.copy()
    existing_cols = df.columns.tolist()

    # sync_ratio is a DERIVED model feature, not a raw DB column. Derive it from
    # measured columns (same formula as standardize_model_inputs) so the handshake
    # does not falsely report it as "missing from DB".
    if "sync_ratio" not in df.columns and {"Shovel_Leakage_Mins", "load_time"}.issubset(df.columns):
        leakage = pd.to_numeric(df["Shovel_Leakage_Mins"], errors="coerce").fillna(0.0)
        load = pd.to_numeric(df["load_time"], errors="coerce").fillna(0.0)
        df["sync_ratio"] = leakage / (load + 0.1)
        existing_cols = df.columns.tolist()

    # Check for Physics presence in model
    # v6.03: Only check TRUE physics pillars (payload, cycle_time, total_cycle_time)
    # 'speed' and 'theoretical_time_min' are behavioral/kinetic - excluded from forensics detection
    physics_indicators = ['payload', 'total_cycle_time', 'cycle_time']
    physics_in_model = [p for p in physics_indicators if p in model_features]
    is_forensic_model = len(physics_in_model) == 0

    # 1. Structural Integrity Check: Intent vs Model Structure
    if intent == "BASELINE" and is_forensic_model:
        print(
            f"!! HANDSHAKE ALERT: Intent is BASELINE but model is FORENSIC. "
            f"Physics columns will be silenced."
        )
    elif intent == "FORENSIC" and not is_forensic_model:
        print(
            f"!! HANDSHAKE ALERT: Intent is FORENSIC but model is BASELINE. "
            f"Behavior signals may be clouded by physics."
        )

    # === PATCH 2: V6.03 KINETIC FEATURE VALIDATION (BOTH MODES) ===
    kinetic_features = ["empty_speed_max", "efficiency_gap_percent", "theoretical_time_min"]
    missing_kinetic = [c for c in kinetic_features if c not in existing_cols]
    if missing_kinetic:
        raise KeyError(
            f"CRITICAL: Kinetic Columns missing from DB: {missing_kinetic}. "
            f"Ensure rebuild_plm_database-v6.03.py was used to generate the database."
        )
    # ===================================================================

    # 2. Column Fill/Validate
    for col in model_features:
        if col not in existing_cols:
            if col in EXPECTED_PHYSICS:
                # Expected silence for Forensic models
                df[col] = 0.0
            else:
                # Unexpected absence of a critical pillar (e.g., speed, shovel_id)
                raise KeyError(
                    f"CRITICAL MISMATCH: Model requires '{col}' but it is missing from DB."
                )

    # 3. PRESERVE ALL COLUMNS for display/analysis (not just model features)
    # Model prediction uses standardize_model_inputs() which selects only needed features
    # This ensures kinetic columns like fuel_waste_liters are available for Loss Ledger
    return df.copy()


def calculate_tkph(
    payload: float,           # Actual payload from PLM (tonnes)
    cycle_speed: float,       # Average speed from 3 trips (km/h)
    cycle_distance: float,    # Total cycle distance (km)
    ambient_temp: float = 48.0,  # Fixed at 48°C per Michelin spec
) -> dict:
    """
    Point #35: Michelin 2700 R49 XDR-B Safety Physics.
    Calculates Real Site TKPH per Michelin specification (Qm × Vm × K1 × K2).

    Parameters:
    - payload: Actual truck payload from PLM (tonnes)
    - cycle_speed: Average speed over 3 trips (km/h)
    - cycle_distance: Total distance for 3 trips (km)
    - ambient_temp: Site ambient temperature (°C), default 48°C

    Returns:
    - Dictionary with TKPH components and final value
    - max_hourly_speed: Max safe hourly speed from tire spec (28 or 26 km/h)
    - hourly_speed_exceeded: True if Vm exceeds tire's max hourly speed
    """
    # Constants
    TARE_WEIGHT = 72.080  # tonnes (HD785-7 empty weight)
    FRONT_WEIGHT_PCT = 0.333  # 33.3% on front axle
    REAR_WEIGHT_PCT = 0.667   # 66.7% on rear axle
    FRONT_TIRES = 2
    REAR_TIRES = 4
    OVERLOAD_FACTOR = 1.10  # 10% overload as per mining practice
    REF_TEMP = 38.0  # Reference temperature for K2 calculation
    LOAD_THRESHOLD = 27.2  # tonnes per tire — boundary between light/heavy load regime
    MAX_DIST_PER_HOUR_LIGHT = 28.0  # km/h — max hourly speed when Qm ≤ 27.2t
    MAX_DIST_PER_HOUR_HEAVY = 26.0  # km/h — max hourly speed when Qm > 27.2t

    # Step 1: Apply 10% overload factor (trucks are always overloaded)
    adjusted_payload = payload * OVERLOAD_FACTOR

    # Step 2: Calculate GVW
    gvw = TARE_WEIGHT + adjusted_payload

    # Step 3: Calculate Qm (average load per tire)
    # Use rear axle as it typically carries more load (66.7%)
    qv_rear = (TARE_WEIGHT * REAR_WEIGHT_PCT) / REAR_TIRES
    qc_rear = (gvw * REAR_WEIGHT_PCT) / REAR_TIRES
    qm_rear = (qv_rear + qc_rear) / 2

    qv_front = (TARE_WEIGHT * FRONT_WEIGHT_PCT) / FRONT_TIRES
    qc_front = (gvw * FRONT_WEIGHT_PCT) / FRONT_TIRES
    qm_front = (qv_front + qc_front) / 2

    # Use maximum Qm (typically rear for loaded truck)
    qm = max(qm_rear, qm_front)  # tonnes per tire

    # Step 4: Vm = Average cycle speed (from PLM data, 3-trip average)
    vm = cycle_speed  # km/h

    # Step 4.5: Max dist./hour safety gate (Page 109 — separate from TKPH formula)
    # The tire has a maximum safe hourly distance. If Qm exceeds the load threshold,
    # the tire is in the heavy regime and the hourly speed limit drops.
    # This is a SAFETY FLAG — it does NOT cap Vm used in TKPH calculation.
    if qm <= LOAD_THRESHOLD:
        max_hourly_speed = MAX_DIST_PER_HOUR_LIGHT
    else:
        max_hourly_speed = MAX_DIST_PER_HOUR_HEAVY
    hourly_speed_exceeded = vm > max_hourly_speed

    # Step 5: K1 coefficient (cycle length > 5 km)
    # K1 lookup table from Michelin spec (Page 174)
    k1_lookup = {
        5: 1.00, 6: 1.04, 7: 1.06, 8: 1.09, 9: 1.10, 10: 1.12,
        15: 1.16, 17: 1.17, 20: 1.19, 25: 1.20, 30: 1.21, 35: 1.22,
        40: 1.22, 45: 1.23, 50: 1.23
    }

    # Interpolate K1 for cycle distance
    distances = sorted(k1_lookup.keys())
    if cycle_distance <= distances[0]:
        k1 = k1_lookup[distances[0]]
    elif cycle_distance >= distances[-1]:
        k1 = k1_lookup[distances[-1]]
    else:
        # Linear interpolation
        for i in range(len(distances) - 1):
            if distances[i] <= cycle_distance <= distances[i+1]:
                d1, d2 = distances[i], distances[i+1]
                k1_1, k1_2 = k1_lookup[d1], k1_lookup[d2]
                k1 = k1_1 + (k1_2 - k1_1) * (cycle_distance - d1) / (d2 - d1)
                break

    # Step 6: K2 coefficient (ambient temperature)
    # Formula from Michelin spec (Page 173)
    if ambient_temp >= REF_TEMP:
        k2 = 1.0 / (1.0 - 0.40 * (ambient_temp - REF_TEMP) / vm)
    else:
        k2 = 1.0 / (1.0 - 0.25 * (ambient_temp - REF_TEMP) / vm)

    # Step 7: Basic Site TKPH
    basic_tkph = qm * vm

    # Step 8: Real Site TKPH
    real_tkph = basic_tkph * k1 * k2

    return {
        'basic_tkph': round(basic_tkph, 2),
        'k1': round(k1, 3),
        'k2': round(k2, 3),
        'real_tkph': round(real_tkph, 2),
        'qm': round(qm, 2),
        'vm': round(vm, 2),
        'gvw': round(gvw, 2),
        'max_hourly_speed': max_hourly_speed,
        'hourly_speed_exceeded': hourly_speed_exceeded
    }


class JITSimulator:
    """
    Point #21: Coupled Simulation Logic

    If Payload increases, Load Time must increase proportionally.
    A heavier truck requires more bucket cycles to fill, adding load time.

    Rule: ~0.8 minutes per extra 10 tons for a standard shovel.
    """

    def __init__(self, model):
        self.model = model

    def get_coupled_adjustments(self, base_payload: float, target_payload: float) -> dict:
        extra_tons = float(target_payload) - float(base_payload)
        added_load_time = (extra_tons / 10.0) * 0.8
        return {"added_load_time": max(0.0, added_load_time)}

    def simulate(self, base_payload: float, target_payload: float) -> float:
        return self.get_coupled_adjustments(base_payload, target_payload)["added_load_time"]


def estimate_mc_std_from_data(df: pd.DataFrame) -> dict:
    return {
        "payload_std": float(df["payload"].std()) if "payload" in df.columns else 2.0,
        "speed_std": float(df["speed"].std()) if "speed" in df.columns else 1.5,
        "idle_std": float(df["idle_time"].std()) if "idle_time" in df.columns else 0.8,
    }


def _safe_categorical_to_int(X: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas Categorical columns back to plain integers for XGBoost.

    Problem: model.predict() with enable_categorical=True uses inplace_predict
    which checks category codes. A Categorical created at inference time has
    different codes from the one the model learned on during training.
    Solution: convert shovel_id and spot_hour to plain int64 — XGBoost
    handles integer categoricals natively without needing pandas Categorical.
    """
    out = X.copy()
    for col in ["shovel_id", "spot_hour"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(-1).astype(int)
    return out


def _predict_safe(model, X: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    """Call model.predict() with XGBoost-safe categorical handling + fallback."""
    prepared = _safe_categorical_to_int(X)
    try:
        return model.predict(prepared[feature_names])
    except Exception:
        retry = prepared.copy()
        try:
            booster = model.get_booster()
            names = booster.feature_names or []
            types = booster.feature_types or []
            if names and types and len(names) == len(types):
                for col, t in zip(names, types):
                    if col in retry.columns and t == "c":
                        retry[col] = pd.Series([np.nan] * len(retry), index=retry.index).astype("category")
            return model.predict(retry[feature_names])
        except Exception:
            if {"payload", "cycle_time"}.issubset(retry.columns):
                payload = pd.to_numeric(retry["payload"], errors="coerce").fillna(0.0)
                cycle = pd.to_numeric(retry["cycle_time"], errors="coerce").replace(0, np.nan)
                heuristic = payload / (cycle / 60.0)
                return heuristic.fillna(0.0).to_numpy()
            return np.zeros(len(retry))


def normalize_spot_hour(series: pd.Series) -> pd.Series:
    if series.dtype.kind in {"i", "u", "f"}:
        return pd.to_numeric(series, errors="coerce").fillna(-1).astype(int)
    normalized = pd.to_datetime(series, errors="coerce").dt.hour
    return normalized.fillna(-1).astype(int)


def apply_column_mapping(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "Payload": "payload",
        "Empty Speed Av.": "speed",
        "Loaded Stop Time": "idle_time",
        "Empty Stop Time": "wait_time",
        "Dumping Time (min)": "unload_time",
        "Dumping Time": "unload_time",
        "Empty Travel Time": "empty_haul_time",
        "Load Time": "load_time",
        "Cycle Time": "cycle_time",
        "Queue Length": "queue_length",
        "Queue Growth": "queue_growth",
        "Shovel Leakage Mins": "Shovel_Leakage_Mins",
        "Truck Laxity Mins": "Truck_Laxity_Mins",
        "arrival_rate": "arrival_rate_tph",
        "service_rate": "service_rate_tph",
        "spot_hr": "spot_hour",
    }
    rename_dict = {k: v for k, v in mapping.items() if k in df.columns and v not in df.columns}
    if rename_dict:
        df = df.rename(columns=rename_dict)
    return df


def apply_forensic_mapping(df: pd.DataFrame) -> pd.DataFrame:
    """Ensures forensic cycle columns from DB are synced into the engine."""
    mapping = {
        "empty_wait_time": "empty_wait_time",
        "Empty Travel Time": "empty_haul_time",
        "Empty Speed Av.": "speed",
        "Empty Stop Time": "wait_time",
    }
    rename_dict = {k: v for k, v in mapping.items() if k in df.columns and v not in df.columns}
    if rename_dict:
        df = df.rename(columns=rename_dict)
    return df


def standardize_model_inputs(df: pd.DataFrame, feature_names: Sequence[str]) -> pd.DataFrame:
    data = apply_column_mapping(df.copy())

    if "sync_ratio" not in data.columns and {"Shovel_Leakage_Mins", "load_time"}.issubset(data.columns):
        leakage = pd.to_numeric(data["Shovel_Leakage_Mins"], errors="coerce").fillna(0.0)
        load = pd.to_numeric(data["load_time"], errors="coerce").fillna(0.0)
        data["sync_ratio"] = leakage / (load + 0.1)

    if "spot_hour" in data.columns:
        data["spot_hour"] = normalize_spot_hour(data["spot_hour"])

    for col in feature_names:
        if col not in data.columns:
            default = -1 if col in {"shovel_id", "spot_hour", "queue_length"} else 0.0
            data[col] = default
        elif col == "spot_hour":
            data[col] = normalize_spot_hour(data[col])
        elif col == "shovel_id":
            data[col] = pd.to_numeric(data[col], errors="coerce").fillna(-1).astype(int)
        elif col == "queue_length":
            data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0).astype(int)
        else:
            data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0.0)

    return data


def calculate_v5_prescription(
    leakage_mins: float,
    current_speed: float,
    service_rate: float,
    distance: float = 3.5,
    payload: float = 91.7,  # Default payload from HD785-7 spec
    ambient_temp: float = 48.0,  # Fixed at 48°C per Michelin spec
) -> Dict[str, float | str]:
    leakage_mins = float(np.nan_to_num(leakage_mins, nan=0.0, posinf=0.0, neginf=0.0))
    leakage_mins = max(0.0, leakage_mins)
    current_speed = float(np.nan_to_num(current_speed, nan=0.0, posinf=0.0, neginf=0.0))
    service_rate = float(np.nan_to_num(service_rate, nan=0.0, posinf=0.0, neginf=0.0))
    distance = max(0.1, float(distance))

    if current_speed <= 0:
        current_speed = 29.0  # v8.0: Optimal empty return speed from PDF

    current_time_min = (distance / current_speed) * 60.0
    min_cycle_time = (distance / 29.0) * 60.0  # v8.0: Optimal speed is 29 km/h in F7
    target_time_min = max(current_time_min - leakage_mins, min_cycle_time)
    req_speed = distance / max(target_time_min / 60.0, 1e-6)

    extra_payload = 0.0
    if req_speed > 60.0:
        req_speed = 60.0
        extra_payload = leakage_mins * (service_rate / 60.0)
        extra_payload = max(0.0, extra_payload)

    # Calculate TKPH using new Michelin-compliant formula
    tkph_result = calculate_tkph(
        payload=payload,
        cycle_speed=req_speed,
        cycle_distance=distance,
        ambient_temp=ambient_temp
    )
    
    # Check against tire rating (XDR3 B E4R *** 27.00 R 49 has TKPH rating of 624)
    tire_tkph_rating = 624.0
    tkph_over_limit = tkph_result["real_tkph"] >= tire_tkph_rating
    speed_exceeded = tkph_result["hourly_speed_exceeded"]

    if tkph_over_limit and speed_exceeded:
        safety_status = "TKPH + SPEED WARNING"
    elif tkph_over_limit:
        safety_status = "TKPH WARNING"
    elif speed_exceeded:
        safety_status = "SPEED WARNING"
    else:
        safety_status = "SAFE"

    return {
        "prescribed_speed": round(req_speed, 1),
        "payload_buffer": round(extra_payload, 1),
        "tkph_risk": safety_status,
        "action": "Speed Pacing" if extra_payload == 0 else "Increase Payload",
        "tkph_details": tkph_result
    }


@dataclass
class BottleneckMetrics:
    feature: str
    correlation: float
    importance: float
    mean_value: float
    std_value: float
    pearson: float
    sample_size: int


# ── Queue-state transition model (4-state Markov) ──────────────────────


def _build_queue_state_series(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Bin queue_length or wait_time into 4 queue states."""
    if "queue_length" in df.columns:
        queue = pd.to_numeric(df["queue_length"], errors="coerce").fillna(0.0)
        bins = [-np.inf, 1, 3, 5, np.inf]
        labels = [
            "No/Low Queue (0-1)",
            "Moderate Queue (2-3)",
            "High Queue (4-5)",
            "Critical Queue (>5)",
        ]
        states = pd.cut(queue, bins=bins, labels=labels, include_lowest=True)
        return states.astype(str), "queue_length"

    if "wait_time" in df.columns:
        wait = pd.to_numeric(df["wait_time"], errors="coerce").fillna(0.0)
        bins = [-np.inf, 2, 5, 8, np.inf]
        labels = [
            "No/Low Queue (0-2 min)",
            "Moderate Queue (2-5 min)",
            "High Queue (5-8 min)",
            "Critical Queue (>8 min)",
        ]
        states = pd.cut(wait, bins=bins, labels=labels, include_lowest=True)
        return states.astype(str), "wait_time"

    flat_state = pd.Series(["Unknown"] * len(df), index=df.index, dtype=str)
    return flat_state, "none"


def build_markov_transition_model(df: pd.DataFrame) -> dict:
    """Compute Markov transition probabilities between queue states."""
    if df.empty:
        return {
            "state_source": "none",
            "state_series": pd.Series(dtype=str),
            "transition_counts": pd.DataFrame(),
            "transition_probs": pd.DataFrame(),
            "current_state": "Unknown",
            "next_state": "Unknown",
            "next_state_prob": 0.0,
            "critical_state": None,
            "critical_prob_from_current": 0.0,
        }

    work_df = df.copy()
    if "Event_Timestamp" in work_df.columns:
        try:
            work_df["_ts"] = pd.to_datetime(work_df["Event_Timestamp"], errors="coerce")
            work_df = work_df.sort_values("_ts", na_position="last").drop(columns=["_ts"])
        except Exception:
            # A dirty/out-of-range timestamp must not break the Markov tab; skip
            # the chronological sort and continue with the original order.
            work_df = df.copy()

    states, state_source = _build_queue_state_series(work_df)
    states = states.fillna("Unknown")

    if len(states) < 2:
        return {
            "state_source": state_source,
            "state_series": states,
            "transition_counts": pd.DataFrame(),
            "transition_probs": pd.DataFrame(),
            "current_state": str(states.iloc[-1]) if len(states) else "Unknown",
            "next_state": "Unknown",
            "next_state_prob": 0.0,
            "critical_state": None,
            "critical_prob_from_current": 0.0,
        }

    from_states = states.iloc[:-1].reset_index(drop=True)
    to_states = states.iloc[1:].reset_index(drop=True)
    transition_counts = pd.crosstab(from_states, to_states)
    transition_probs = transition_counts.div(transition_counts.sum(axis=1), axis=0).fillna(0.0)

    current_state = str(states.iloc[-1])
    if current_state in transition_probs.index and transition_probs.loc[current_state].sum() > 0:
        row = transition_probs.loc[current_state]
        next_state = str(row.idxmax())
        next_state_prob = float(row.max())
    else:
        state_freq = states.value_counts(normalize=True)
        next_state = str(state_freq.idxmax()) if not state_freq.empty else "Unknown"
        next_state_prob = float(state_freq.max()) if not state_freq.empty else 0.0

    critical_state = next((c for c in transition_probs.columns if "Critical Queue" in c), None)
    critical_prob_from_current = 0.0
    if critical_state is not None and current_state in transition_probs.index:
        critical_prob_from_current = float(transition_probs.loc[current_state, critical_state])

    return {
        "state_source": state_source,
        "state_series": states,
        "transition_counts": transition_counts,
        "transition_probs": transition_probs,
        "current_state": current_state,
        "next_state": next_state,
        "next_state_prob": next_state_prob,
        "critical_state": critical_state,
        "critical_prob_from_current": critical_prob_from_current,
    }


def add_markov_features(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich a dataframe with Markov queue-state features for ML models."""
    markov = build_markov_transition_model(df)
    if markov and markov.get("critical_prob_from_current") is not None:
        df = df.copy()
        df["markov_critical_prob"] = markov["critical_prob_from_current"]
        df["markov_current_queue_state"] = markov["current_state"]
    return df


class BottleneckAnalyzer:
    def __init__(self, model=None, min_samples: int = 30, importance_weight: float = 1.0) -> None:
        self.model = model
        self.min_samples = min_samples
        self.importance_weight = importance_weight
        self.importance_lookup = self._build_importance_lookup()

    def _build_importance_lookup(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        names = getattr(self.model, "feature_names_in_", None)
        importances = getattr(self.model, "feature_importances_", None)
        if names is None or importances is None:
            return {}
        total = float(np.sum(importances)) if len(importances) else 0.0
        lookup: Dict[str, float] = {}
        for name, imp in zip(names, importances):
            lookup[name] = float(imp) / total if total > 0 else float(imp)
        return lookup

    def _ensure_target(self, df: pd.DataFrame, target_col: str) -> Optional[pd.Series]:
        if target_col in df.columns:
            return pd.to_numeric(df[target_col], errors="coerce")
        if {"payload", "cycle_time"}.issubset(df.columns):
            cycle = pd.to_numeric(df["cycle_time"], errors="coerce").replace(0, np.nan)
            payload = pd.to_numeric(df["payload"], errors="coerce")
            throughput = payload / (cycle / 60.0)
            df[target_col] = throughput
            return throughput
        return None

    def identify_primary_bottleneck(
        self,
        df: pd.DataFrame,
        target_col: str = "throughput",
    ) -> Tuple[str, List[BottleneckMetrics]]:
        data = apply_column_mapping(df.copy())
        target_series = self._ensure_target(data, target_col)
        if target_series is None or target_series.dropna().empty:
            return "wait_time", []

        # Enrich with Markov queue-state features
        data = add_markov_features(data)

        candidates = [c for c in BOTTLENECK_FEATURE_CANDIDATES if c in data.columns and c != target_col]
        if not candidates:
            candidates = [c for c in data.select_dtypes(include=[np.number]).columns if c != target_col]

        metrics: List[BottleneckMetrics] = []
        score_map: Dict[str, float] = {}

        for feature in candidates:
            feat = pd.to_numeric(data[feature], errors="coerce")
            valid = target_series.notna() & feat.notna()
            n = int(valid.sum())
            if n < self.min_samples:
                continue

            feat_valid = feat[valid]
            targ_valid = target_series[valid]
            if feat_valid.nunique() < 2 or targ_valid.nunique() < 2:
                continue

            spearman = feat_valid.corr(targ_valid, method="spearman")
            pearson = feat_valid.corr(targ_valid, method="pearson")
            spearman = 0.0 if pd.isna(spearman) else float(spearman)
            pearson = 0.0 if pd.isna(pearson) else float(pearson)

            importance = self.importance_lookup.get(feature, 0.0)
            score = abs(spearman) + self.importance_weight * importance

            metrics.append(
                BottleneckMetrics(
                    feature=feature,
                    correlation=spearman,
                    importance=importance,
                    mean_value=float(feat_valid.mean()),
                    std_value=float(feat_valid.std(ddof=0) if n > 1 else 0.0),
                    pearson=pearson,
                    sample_size=n,
                )
            )
            score_map[feature] = score

        if not metrics:
            return "wait_time", []

        primary = max(metrics, key=lambda m: score_map.get(m.feature, 0.0)).feature
        return primary, metrics


class BayesianOptimizer:
    def __init__(self, model, df: pd.DataFrame) -> None:
        self.model = model
        self.df = df

        speed_base = 20.0
        speed_min = 15.0
        speed_max = 35.0
        if "Empty Speed Av." in df.columns:
            speed_base = float(pd.to_numeric(df["Empty Speed Av."], errors="coerce").dropna().mean())
            speed_min = max(5.0, speed_base * 0.7)
            speed_max = min(65.0, speed_base * 1.3)
        elif "speed" in df.columns:
            speed_base = float(pd.to_numeric(df["speed"], errors="coerce").dropna().mean())
            speed_min = max(5.0, speed_base * 0.7)
            speed_max = min(65.0, speed_base * 1.3)

        self.parameter_ranges = {
            "payload": (80.0, 120.0),
            "speed": (speed_min, speed_max),
            "idle": (2.0, 12.0),
            "load_time": (2.0, 6.0),
        }

    def objective(self, trial: optuna.trial.Trial) -> float:
        X = self.df.copy()
        params = {
            "payload": trial.suggest_float("payload", *self.parameter_ranges["payload"]),
            "speed": trial.suggest_float("speed", *self.parameter_ranges["speed"]),
            "idle": trial.suggest_float("idle", *self.parameter_ranges["idle"]),
            "load_time": trial.suggest_float("load_time", *self.parameter_ranges["load_time"]),
        }
        if "payload" in X.columns:
            X["payload"] = params["payload"]
        if "speed" in X.columns:
            X["speed"] = params["speed"]
        if "idle_time" in X.columns:
            X["idle_time"] = params["idle"]
        if "load_time" in X.columns:
            X["load_time"] = params["load_time"]

        X = standardize_model_inputs(X, self.model.feature_names_in_)
        X = _safe_categorical_to_int(X)

        pred = _predict_safe(self.model, X, list(self.model.feature_names_in_))
        return float(np.mean(pred))


def run_bayesian_optimization(model, df: pd.DataFrame, n_trials: int = 200) -> Dict[str, float]:
    optimizer = BayesianOptimizer(model, df)
    study = optuna.create_study(direction="maximize")
    study.optimize(optimizer.objective, n_trials=n_trials)
    return study.best_params


class MonteCarloSimulator:
    def __init__(self, model, n_simulations: int = 1000,
                 payload_std: float | None = None,
                 speed_std: float | None = None,
                 idle_std: float | None = None) -> None:
        self.model = model
        self.n_simulations = n_simulations
        self.payload_std = payload_std if payload_std is not None else 2.0
        self.speed_std = speed_std if speed_std is not None else 1.5
        self.idle_std = idle_std if idle_std is not None else 0.8

    def simulate(self, df: pd.DataFrame, params: Dict[str, float]) -> Dict[str, float | List[float]]:
        results: List[float] = []
        for _ in range(self.n_simulations):
            X = df.copy()
            payload = np.random.normal(params.get("payload", 0), self.payload_std)
            speed = np.random.normal(params.get("speed", 0), self.speed_std)
            idle = np.random.normal(params.get("idle", params.get("idle_time", 0)), self.idle_std)

            if "payload" in X.columns:
                X["payload"] = payload
            if "speed" in X.columns:
                X["speed"] = speed
            if "idle_time" in X.columns:
                X["idle_time"] = idle

            X = standardize_model_inputs(X, self.model.feature_names_in_)
            X = _safe_categorical_to_int(X)

            pred = _predict_safe(self.model, X, list(self.model.feature_names_in_))
            results.append(float(np.mean(pred)))

        samples = np.array(results)
        return {
            "mean_throughput": float(samples.mean()),
            "min_throughput": float(samples.min()),
            "max_throughput": float(samples.max()),
            "std": float(samples.std()),
            "samples": samples.tolist(),
        }



@dataclass
class SyncOptimizationResult:
    target_shovel: int
    optimal_truck_speed: float
    expected_leakage_ba: float
    expected_laxity_ab: float
    fuel_saving_potential: float


class SyncHaulageOptimizationEngine:
    def __init__(self, model, df: pd.DataFrame) -> None:
        self.model = model
        self.df = df

    def objective(self, trial: optuna.trial.Trial, shovel_id: int) -> float:
        speed_adj = trial.suggest_float("speed_adjustment", 0.7, 1.2)
        payload_adj = trial.suggest_float("payload_target", 90.0, 110.0)

        test_df = self.df[self.df["shovel_id"] == shovel_id].copy()
        if test_df.empty:
            return 0.0

        speed_base = 20.0
        if "speed" in test_df.columns:
            speed_base = float(pd.to_numeric(test_df["speed"], errors="coerce").mean())

        if "speed" in test_df.columns:
            test_df["speed"] = speed_base * speed_adj
        if "payload" in test_df.columns:
            test_df["payload"] = payload_adj

        test_df = standardize_model_inputs(test_df, self.model.feature_names_in_)
        test_df = _safe_categorical_to_int(test_df)

        preds = _predict_safe(self.model, test_df, list(self.model.feature_names_in_))
        avg_prod = float(np.mean(preds))
        leakage = float(pd.to_numeric(test_df.get("Shovel_Leakage_Mins", pd.Series([0.0])), errors="coerce").mean())
        if (1.0 / speed_adj) > 1.05 and leakage > 0.5:
            return 0.0
        return avg_prod


def run_sync_optimization(
    model,
    df: pd.DataFrame,
    shovel_id: int,
    n_trials: int = 100,
) -> Optional[SyncOptimizationResult]:
    engine = SyncHaulageOptimizationEngine(model, df)
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: engine.objective(trial, shovel_id), n_trials=n_trials)

    shovel_df = df[df["shovel_id"] == shovel_id]
    if shovel_df.empty:
        return None

    expected_leakage = float(pd.to_numeric(shovel_df.get("Shovel_Leakage_Mins", pd.Series([0.0])), errors="coerce").mean())
    expected_laxity = float(pd.to_numeric(shovel_df.get("Truck_Laxity_Mins", pd.Series([0.0])), errors="coerce").mean())

    speed_adj = float(study.best_params.get("speed_adjustment", 1.0))
    current_avg_speed = float(
        pd.to_numeric(shovel_df.get("speed", pd.Series([20.0])), errors="coerce").mean()
    )
    if speed_adj < 1.0:
        speed_reduction = current_avg_speed - (current_avg_speed * speed_adj)
        fuel_saving_potential = round(speed_reduction * 1.02, 2)
    else:
        fuel_saving_potential = 0.0

    return SyncOptimizationResult(
        target_shovel=int(shovel_id),
        optimal_truck_speed=float(study.best_params.get("speed_adjustment", 1.0)),
        expected_leakage_ba=expected_leakage,
        expected_laxity_ab=expected_laxity,
        fuel_saving_potential=fuel_saving_potential,
    )


class SyncMonteCarloSimulator:
    def __init__(self, model, n_simulations: int = 1000,
                 arrival_variance_std: float | None = None) -> None:
        self.model = model
        self.n_simulations = n_simulations
        self.arrival_variance_std = arrival_variance_std if arrival_variance_std is not None else 0.1

    def simulate_sync_stability(self, df: pd.DataFrame) -> Dict[str, float | Tuple[float, float]]:
        leakage_results: List[float] = []
        throughput_results: List[float] = []
        X = standardize_model_inputs(df.copy(), self.model.feature_names_in_)
        X = _safe_categorical_to_int(X)

        for _ in range(self.n_simulations):
            arrival_variance = np.random.normal(1.0, self.arrival_variance_std)
            pred = _predict_safe(self.model, X, list(self.model.feature_names_in_))
            throughput_results.append(float(np.mean(pred) * arrival_variance))
            if "Shovel_Leakage_Mins" in X.columns:
                leakage_results.append(float(pd.to_numeric(X["Shovel_Leakage_Mins"], errors="coerce").mean()))

        return {
            "mean_tph": float(np.mean(throughput_results)),
            "risk_of_starvation": float(np.percentile(throughput_results, 5)),
            "confidence_interval": (float(np.min(throughput_results)), float(np.max(throughput_results))),
            "avg_leakage": float(np.mean(leakage_results)) if leakage_results else 0.0,
        }


class OptimalTransportDispatcher:
    """Earth Mover's Distance solver for truck-to-shovel dispatch.
    
    Computes the theoretical minimum-cost dispatch assignment given truck
    supply at each shovel, shovel capacity, and haul cost. The output flow
    matrix can be compared against actual dispatch to derive the
    Dispatch Efficiency Gap (DEG) — a KPI showing how close actual
    dispatch is to theoretical optimal.
    """

    def compute_dispatch(
        self,
        truck_supply: List[int],
        shovel_capacity: List[int],
        haul_cost: List[List[int]],
    ) -> np.ndarray:
        return ot.emd(truck_supply, shovel_capacity, haul_cost)

    @staticmethod
    def extract_dispatch_inputs(df: pd.DataFrame) -> dict:
        """Extract truck_supply, shovel_capacity, and haul_cost from PLM data."""
        if "shovel_id" not in df.columns:
            return {}
        shovels = df["shovel_id"].dropna().unique()
        shovels = [s for s in shovels if s >= 0]
        if len(shovels) < 2:
            return {}

        supply = []
        capacity = []
        cost_matrix = []

        for sid in sorted(shovels):
            s_df = df[df["shovel_id"] == sid]
            n_trucks = int(s_df.get("truck_id", s_df.index).nunique())
            supply.append(max(n_trucks, 1))

            if "service_rate_tph" in s_df.columns:
                cap = float(pd.to_numeric(s_df["service_rate_tph"], errors="coerce").mean())
                capacity.append(max(int(cap), 10))
            elif "throughput" in s_df.columns:
                cap = float(pd.to_numeric(s_df["throughput"], errors="coerce").mean())
                capacity.append(max(int(cap), 10))
            else:
                capacity.append(max(n_trucks * 3, 10))

        if len(supply) < 2:
            return {}

        for sid_from in sorted(shovels):
            row = []
            for sid_to in sorted(shovels):
                if sid_from == sid_to:
                    row.append(0)
                else:
                    if "distance" in df.columns:
                        d = pd.to_numeric(
                            df[(df["shovel_id"] == sid_from) | (df["shovel_id"] == sid_to)]["distance"],
                            errors="coerce",
                        ).mean()
                        row.append(max(int(d * 10), 10))
                    elif "cycle_time" in df.columns:
                        ct = pd.to_numeric(df["cycle_time"], errors="coerce").mean()
                        row.append(max(int(ct * 2), 10))
                    else:
                        row.append(50)
            cost_matrix.append(row)

        return {
            "truck_supply": supply,
            "shovel_capacity": capacity,
            "haul_cost": cost_matrix,
            "n_shovels": len(shovels),
        }

    def compute_efficiency_gap(self, df: pd.DataFrame) -> dict:
        """Compute Dispatch Efficiency Gap (DEG) from PLM data.
        
        Returns dict with optimal_cost, actual_cost, deg_pct, or empty dict
        if data is insufficient.
        """
        inputs = self.extract_dispatch_inputs(df)
        if not inputs:
            return {}

        optimal_flow = self.compute_dispatch(
            inputs["truck_supply"],
            inputs["shovel_capacity"],
            inputs["haul_cost"],
        )

        optimal_cost = float(np.sum(optimal_flow * inputs["haul_cost"]))

        actual_cost = 0.0
        if "shovel_id" in df.columns and "distance" in df.columns:
            for sid in sorted(
                s for s in df["shovel_id"].dropna().unique() if s >= 0
            ):
                s_df = df[df["shovel_id"] == sid]
                d = float(pd.to_numeric(s_df.get("distance", pd.Series([0.0])), errors="coerce").mean())
                n = len(s_df)
                actual_cost += d * n * 0.1

        if actual_cost > 0 and optimal_cost > 0:
            deg_pct = round((actual_cost - optimal_cost) / optimal_cost * 100, 1)
        else:
            deg_pct = 0.0

        return {
            "optimal_cost": round(optimal_cost, 1),
            "actual_cost": round(actual_cost, 1) if actual_cost > 0 else None,
            "deg_pct": deg_pct,
            "n_shovels": inputs["n_shovels"],
        }

