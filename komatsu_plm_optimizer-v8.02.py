"""KOMATSU PLM OPTIMIZER - BUILD 8.02 (TKPH MICHELIN FIX).
 
Design flow:
1) What is happening now (Operational Truth)
2) What is being lost and why (Loss Ledger)
3) How to recover using elastic levers (Recovery Simulator)
4) Queue Transition Model
5) Safety + execution exports

Changes from v8.01:
- UPDATED: TKPH calculation to use Michelin Real Site formula (Qm × Vm × K1 × K2)
- UPDATED: Thermal limit to tire rating (624 TKPH for XDR3 B E4R *** 27.00 R 49)
- FIXED: calculate_tkph() function now uses proper overload factor and K1/K2 coefficients
- REMOVED: MarkovEnhancedMonteCarloSimulator (fake 5-state Markov model)
- RENAMED: "Markov Next-State" tab to "Queue Transition Model"

v8.02b (May 26):
- MOVED: build_markov_transition_model to engine — exported from haulage_optimization_engine
- ADDED: Dispatch Efficiency Gap (DEG) metric in Operational Truth tab
- ADDED: Markov critical probability features fed into BottleneckAnalyzer
- ADDED: OptimalTransportDispatcher exported and wired with compute_efficiency_gap()
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


MODULE_PATH = Path(__file__).parent / "haulage_optimization_engine-v8.0.py"
SPEC = importlib.util.spec_from_file_location("haulage_opt_v802", MODULE_PATH)
haulage_opt = importlib.util.module_from_spec(SPEC)
sys.modules["haulage_opt_v802"] = haulage_opt
SPEC.loader.exec_module(haulage_opt)

BottleneckAnalyzer = haulage_opt.BottleneckAnalyzer
calculate_v5_prescription = haulage_opt.calculate_v5_prescription
calculate_tkph = haulage_opt.calculate_tkph
OptimalTransportDispatcher = haulage_opt.OptimalTransportDispatcher
run_bayesian_optimization = haulage_opt.run_bayesian_optimization
MonteCarloSimulator = haulage_opt.MonteCarloSimulator
standardize_model_inputs = haulage_opt.standardize_model_inputs
perform_forensic_handshake = haulage_opt.perform_forensic_handshake
MODEL_FEATURE_COLUMNS = haulage_opt.MODEL_FEATURE_COLUMNS
JITSimulator = haulage_opt.JITSimulator
estimate_mc_std_from_data = haulage_opt.estimate_mc_std_from_data
build_markov_transition_model = haulage_opt.build_markov_transition_model
add_markov_features = haulage_opt.add_markov_features


DEFAULT_UNTRACKED_TIME_INPUTS = {
    "diesel_fill_minutes": 10.0,
    "blasting_minutes": 20.0,
    "breakfast_minutes": 40.0,
    "breakfast_trucks": 10,
}


st.set_page_config(page_title="Komatsu PLM Optimizer v8.02", layout="wide")


# ---------------------------------------------------------------------------
# v8.03 SCHEMA BRIDGE
#
# The v8 rebuild renamed two columns. The dashboard still asks for the old names,
# so `df.get("cycle_time", ...)` silently returned 0.0 and the Operational Truth
# cards showed Avg Cycle 0.00 and Operational Hours 1. Map once, at load.
# ---------------------------------------------------------------------------
SCHEMA_ALIASES = {
    "total_cycle_time": "cycle_time",
    "fuel_rate_liters_per_hour": "fuel_rate",
}


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Map the v8 database's column names onto the names this file expects."""
    for source_col, expected_col in SCHEMA_ALIASES.items():
        if expected_col not in df.columns and source_col in df.columns:
            df[expected_col] = df[source_col]
    return df


def missing_model_features(df: pd.DataFrame, model_features: list[str]) -> list[str]:
    """Model features this database genuinely does not carry.

    `sync_ratio` is derivable from measured leakage and load time, so it is not
    counted as missing - a derivation is not a fabricated input.
    """
    missing = []
    for feature in model_features:
        if feature in df.columns:
            continue
        if feature == "sync_ratio" and {
            "Shovel_Leakage_Mins",
            "load_time",
        }.issubset(df.columns):
            continue
        missing.append(feature)
    return missing


@st.cache_data
def load_data(db_path: str) -> pd.DataFrame:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM plm_data", conn)
    finally:
        conn.close()
    if df.empty:
        raise ValueError("Table plm_data is empty")
    return normalize_schema(df)


@st.cache_resource
def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    import xgboost as xgb
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    model.set_params(enable_categorical=True, tree_method="hist")
    return model


def _feature_names_from_model(model, df: pd.DataFrame) -> list[str]:
    raw = getattr(model, "feature_names_in_", None)
    if raw is not None:
        vals = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        vals = [str(v) for v in vals]
        if vals:
            return vals
    try:
        booster_names = model.get_booster().feature_names
        if booster_names:
            return [str(v) for v in booster_names]
    except Exception:
        pass
    return [c for c in MODEL_FEATURE_COLUMNS if c in df.columns]


def _prepare_for_predict(model, X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    try:
        booster = model.get_booster()
        names = booster.feature_names or []
        types = booster.feature_types or []
        if names and types and len(names) == len(types):
            for col, typ in zip(names, types):
                if col not in out.columns:
                    continue
                if typ == "c":
                    out[col] = pd.to_numeric(out[col], errors="coerce").fillna(-1).astype(int).astype("category")
                else:
                    out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    except Exception:
        pass
    return out


def _heuristic_throughput(df: pd.DataFrame) -> pd.Series:
    if {"payload", "cycle_time"}.issubset(df.columns):
        payload = pd.to_numeric(df["payload"], errors="coerce").fillna(0.0)
        cycle = pd.to_numeric(df["cycle_time"], errors="coerce").replace(0, np.nan)
        tph = payload / (cycle / 60.0)
        return tph.fillna(0.0)
    return pd.Series([0.0] * len(df), index=df.index)


def predict_tph(model, df: pd.DataFrame) -> pd.Series:
    if model is None:
        return _heuristic_throughput(df)
    feature_names = _feature_names_from_model(model, df)
    missing = missing_model_features(df, feature_names)
    if missing:
        # v8.03: do NOT run the model on fabricated inputs. Missing features used to
        # be filled with 0.0, which overstated throughput by ~3.2x (638 vs 200 t/h).
        return _heuristic_throughput(df)
    X = standardize_model_inputs(df.copy(), feature_names)
    X = _prepare_for_predict(model, X[feature_names])
    try:
        return pd.Series(model.predict(X), index=X.index)
    except Exception:
        return _heuristic_throughput(df)


def fleet_snapshot(df: pd.DataFrame, tph_series: pd.Series, op_mode: str = "BASELINE", physics_summary: dict = None) -> dict[str, Any]:
    """v5.08: Mode-aware fleet snapshot with enhanced FORENSIC derivation."""
    trucks_col = "truck_id" if "truck_id" in df.columns else ("truck_no" if "truck_no" in df.columns else None)
    if trucks_col:
        truck_vals = df[trucks_col].astype(str).str.strip()
        truck_vals = truck_vals.replace({"": np.nan, "nan": np.nan, "None": np.nan})
        truck_count = truck_vals.dropna().nunique()
    else:
        truck_count = 0

    raw_payload = float(pd.to_numeric(df.get("payload", pd.Series([0.0])), errors="coerce").mean())
    raw_cycle = float(pd.to_numeric(df.get("cycle_time", pd.Series([0.0])), errors="coerce").mean())
    raw_total_ton = float(pd.to_numeric(df.get("payload", pd.Series([0.0])), errors="coerce").sum())
    raw_hours = float(pd.to_numeric(df.get("cycle_time", pd.Series([0.0])), errors="coerce").sum()) / 60.0

    tph_mean = float(pd.to_numeric(tph_series, errors="coerce").mean())

    # v5.08 FIX: In FORENSIC mode, derive values from physics_summary or tph_series
    if op_mode == "FORENSIC":
        if physics_summary:
            payload_mean_phys = physics_summary.get('payload_mean', 0.0)
            cycle_mean_phys = physics_summary.get('cycle_time_mean', 0.0)

            if payload_mean_phys > 0 and raw_payload == 0:
                raw_payload = payload_mean_phys
            if cycle_mean_phys > 0 and raw_cycle == 0:
                raw_cycle = cycle_mean_phys

        if raw_payload == 0.0 and tph_mean > 0:
            avg_cycle = raw_cycle if raw_cycle > 0 else 30.0
            derived_payload = tph_mean * (avg_cycle / 60.0)
            raw_payload = derived_payload
            raw_total_ton = derived_payload * len(df)

        if raw_cycle == 0.0 and tph_mean > 0 and raw_payload > 0:
            derived_cycle = (raw_payload / tph_mean) * 60.0 if tph_mean > 0 else 30.0
            raw_cycle = derived_cycle
            raw_hours = derived_cycle * len(df) / 60.0

    # v5.08 FIX: Ensure baseline_tph is never 0
    baseline_tph = tph_mean
    if baseline_tph == 0:
        baseline_tph = (raw_payload / (raw_cycle / 60.0)) if raw_cycle > 0 else 100.0

    # v5.08 FIX: Ensure total_ton_moved is never 0
    if raw_total_ton == 0 and baseline_tph > 0 and raw_hours > 0:
        raw_total_ton = baseline_tph * raw_hours
    elif raw_total_ton == 0 and raw_payload > 0:
        raw_total_ton = raw_payload * len(df)

    if raw_hours == 0 and raw_cycle > 0:
        raw_hours = len(df) * raw_cycle / 60.0
    elif raw_hours == 0:
        raw_hours = 1.0

    # v8.03: a column of placeholders is not one shovel. If every row carries the
    # -1 sentinel, the count is unknown - report None, never 1.
    shovel_series = pd.to_numeric(
        df.get("shovel_id", pd.Series(dtype="float64")), errors="coerce"
    )
    shovel_series = shovel_series[shovel_series >= 0]
    shovel_count = int(shovel_series.nunique()) if not shovel_series.empty else None

    return {
        "cycles": int(len(df)),
        "trucks": int(truck_count),
        "shovels": shovel_count,
        "avg_payload": raw_payload,
        "avg_cycle": raw_cycle,
        "avg_wait": float(pd.to_numeric(df.get("wait_time", pd.Series([0.0])), errors="coerce").mean()),
        "avg_idle": float(pd.to_numeric(df.get("idle_time", pd.Series([0.0])), errors="coerce").mean()),
        "total_ton_moved": raw_total_ton,
        "operational_hours": raw_hours,
        "baseline_tph": baseline_tph,
    }


def build_loss_ledger(df: pd.DataFrame, baseline_tph: float, physics_summary: dict = None, op_mode: str = "BASELINE") -> pd.DataFrame:
    """v5.09: Enhanced with separate handling for kinetic components + fuel-first ordering."""

    time_components = [
        ("wait_time", "Queue/Wait Delay", True),
        ("idle_time", "Idle Delay", True),
        ("Shovel_Leakage_Mins", "Shovel Leakage (B-A)", True),
        ("Truck_Laxity_Mins", "Truck Laxity (A-B)", True),
        ("unload_time", "Dumping Duration", False),
        ("load_time", "Loading Duration", False),
        ("empty_haul_time", "Empty Haul Travel", False),
    ]

    kinetic_components = [
        ("efficiency_gap_percent", "Kinetic Efficiency Gap", True),
        ("fuel_waste_liters", "Fuel Waste (Aggression)", True),
    ]

    if op_mode == "FORENSIC" and physics_summary:
        cycle_mean = physics_summary.get('cycle_time_mean', 30.0)
        payload_mean = physics_summary.get('payload_mean', 80.0)
    else:
        cycle_mean = float(pd.to_numeric(df.get("cycle_time", pd.Series([0.0])), errors="coerce").mean())
        payload_mean = float(pd.to_numeric(df.get("payload", pd.Series([0.0])), errors="coerce").mean())

    rows = []

    for col, label, controllable in kinetic_components:
        if col not in df.columns:
            continue
        avg_value = float(pd.to_numeric(df[col], errors="coerce").fillna(0.0).mean())
        total_value = float(pd.to_numeric(df[col], errors="coerce").fillna(0.0).sum())
        rows.append({
            "component": label,
            "column": col,
            "elasticity": "elastic" if controllable else "inelastic",
            "mins_per_cycle": round(avg_value, 2),
            "fleet_total_minutes": total_value,
            "tph_equivalent_loss": 0.0,
            "unit": "liters" if "liters" in label.lower() else "percent",
            "is_kinetic": True,
        })

    for col, label, controllable in time_components:
        if col not in df.columns:
            continue
        mins_per_cycle = float(pd.to_numeric(df[col], errors="coerce").fillna(0.0).mean())
        fleet_mins = float(pd.to_numeric(df[col], errors="coerce").fillna(0.0).sum())
        reduced_cycle = max(1e-3, cycle_mean - mins_per_cycle)
        best_case_tph = payload_mean / (reduced_cycle / 60.0) if payload_mean > 0 else 0.0
        tph_loss_equiv = max(0.0, best_case_tph - baseline_tph)
        rows.append({
            "component": label,
            "column": col,
            "elasticity": "elastic" if controllable else "inelastic",
            "mins_per_cycle": round(mins_per_cycle, 3),
            "fleet_total_minutes": fleet_mins,
            "tph_equivalent_loss": round(tph_loss_equiv, 3),
            "unit": "min",
            "is_kinetic": False,
        })

    ledger = pd.DataFrame(rows)

    # v5.09: If ledger empty after processing, show debug info
    if ledger.empty:
        st.warning("Loss Ledger is empty - no valid loss columns found in data")
        return ledger

    # v5.09: Sort - kinetic first (unit in ['liters', 'percent']), then time components by fleet_total_minutes DESC
    if 'unit' in ledger.columns:
        kinetic_rows = ledger[ledger['unit'].isin(['liters', 'percent'])].copy()
        time_rows = ledger[~ledger['unit'].isin(['liters', 'percent'])].copy()
    else:
        kinetic_rows = ledger[ledger.get("is_kinetic", False) == True].copy() if "is_kinetic" in ledger.columns else pd.DataFrame()
        time_rows = ledger[~ledger["is_kinetic"].fillna(False)].copy() if "is_kinetic" in ledger.columns else ledger.copy()

    if not time_rows.empty:
        time_rows = time_rows.sort_values("fleet_total_minutes", ascending=False)

    if not kinetic_rows.empty and not time_rows.empty:
        ledger = pd.concat([kinetic_rows, time_rows], ignore_index=True)
    elif not kinetic_rows.empty:
        ledger = kinetic_rows
    elif not time_rows.empty:
        ledger = time_rows

    return ledger.reset_index(drop=True)


def _resolve_first_available_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def build_operational_cycle_breakdown(df: pd.DataFrame, physics_summary: dict = None, op_mode: str = "BASELINE") -> tuple[pd.DataFrame, dict[str, str]]:
    """v5.08: Enhanced with physics_summary support and column fallback mappings."""

    column_map = {
        'loaded_haul_time': ['loaded_haul_time', 'Loaded Travel Time', 'loaded_travel_time'],
        'empty_wait_time': ['empty_wait_time', 'Empty Wait Time', 'empty_wait', 'Truck_Laxity_Mins'],
        'empty_haul_time': ['empty_haul_time', 'Empty Travel Time', 'empty_travel_time'],
        'load_time': ['load_time', 'Load Time'],
        'unload_time': ['unload_time', 'Dump Time', 'Dumping Time'],
        'wait_time': ['wait_time', 'Wait Time', 'Queue Wait'],
    }

    def get_column_value(df, col_names, default=0.0):
        for name in col_names:
            if name in df.columns:
                val = pd.to_numeric(df[name], errors="coerce")
                if not val.isna().all():
                    return float(val.mean())
        return default

    if op_mode == "FORENSIC" and physics_summary:
        metrics = {
            "Load": physics_summary.get('load_time_mean', get_column_value(df, column_map['load_time'])),
            "Loaded Travel": physics_summary.get('loaded_haul_time_mean', get_column_value(df, column_map['loaded_haul_time'])),
            "Wait (Shovel)": physics_summary.get('wait_time_mean', get_column_value(df, column_map['wait_time'])),
            "Dump": physics_summary.get('unload_time_mean', get_column_value(df, column_map['unload_time'])),
            "Empty Travel": physics_summary.get('empty_haul_time_mean', get_column_value(df, column_map['empty_haul_time'])),
            "Empty Wait (Backtrack)": physics_summary.get('empty_wait_time_mean', get_column_value(df, column_map['empty_wait_time'])),
        }
    else:
        metrics = {
            "Load": get_column_value(df, column_map['load_time']),
            "Loaded Travel": get_column_value(df, column_map['loaded_haul_time']),
            "Wait (Shovel)": get_column_value(df, column_map['wait_time']),
            "Dump": get_column_value(df, column_map['unload_time']),
            "Empty Travel": get_column_value(df, column_map['empty_haul_time']),
            "Empty Wait (Backtrack)": get_column_value(df, column_map['empty_wait_time']),
        }

    bd_df = pd.DataFrame({
        "Load": [metrics["Load"]],
        "Loaded Travel": [metrics["Loaded Travel"]],
        "Wait (Shovel)": [metrics["Wait (Shovel)"]],
        "Dump": [metrics["Dump"]],
        "Empty Travel": [metrics["Empty Travel"]],
        "Empty Wait (Backtrack)": [metrics["Empty Wait (Backtrack)"]],
    })
    return bd_df, metrics


_DATE_LO = np.datetime64("1970-01-01T00:00:00", "s")
_DATE_HI = np.datetime64("2100-12-31T23:59:59", "s")


def _safe_datetime_series(values, index=None, **kwargs) -> pd.Series:
    """Parse timestamps without ever overflowing pandas' datetime range.

    Second resolution is used because it can represent any real-world date, so a
    dirty far-future value (e.g. a year-9999 sentinel) cannot overflow the
    nanosecond dtype during ``fillna``/``floor``. Unparseable or implausible
    values become NaT, i.e. they are treated as missing rather than invented.
    """
    if index is None:
        index = getattr(values, "index", None)
    empty = pd.Series(pd.NaT, index=index, dtype="datetime64[s]")
    try:
        parsed = pd.to_datetime(values, errors="coerce", **kwargs)
    except Exception:
        return empty
    if isinstance(parsed, pd.DatetimeIndex):
        parsed = pd.Series(parsed, index=index)
    try:
        parsed = parsed.astype("datetime64[s]")
    except Exception:
        return empty
    mask = parsed.notna() & (parsed >= _DATE_LO) & (parsed <= _DATE_HI)
    return parsed.where(mask)


def _parse_first_available_dates(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[s]")
    for candidate in candidates:
        if candidate not in df.columns:
            continue
        for kwargs in ({}, {"dayfirst": True}):
            trial = _safe_datetime_series(df[candidate], df.index, **kwargs)
            parsed = parsed.fillna(trial)
            if parsed.notna().all():
                return parsed
    return parsed


def build_24_hour_truck_day_breakdown(
    df: pd.DataFrame,
    untracked_inputs: dict[str, float | int] | None = None,
    physics_summary: dict = None,
    op_mode: str = "BASELINE",
) -> tuple[pd.Series, dict[str, int | float]]:
    truck_col = next(
        (col for col in ["truck_id", "truck_no", "Truck_No", "Truck ID", "TruckID", "Truck_Number"] if col in df.columns),
        None,
    )
    if truck_col is None:
        return pd.Series(dtype=float), {"truck_days": 0, "valid_days": 0, "excluded_days": 0, "clipped_days": 0}

    truck_series = df[truck_col].astype(str).str.strip()
    truck_series = truck_series.replace({"": np.nan, "nan": np.nan, "None": np.nan})

    dump_day = _parse_first_available_dates(
        df,
        ["full_dump_datetime", "dump_date", "Dumping Date", "Dumping_Date", "New_Dumping_date", "NewDD", "Event_Timestamp"],
    ).dt.floor("D")

    # FIX: Extract actual per-cycle times instead of using global means from build_operational_cycle_breakdown
    physics_keys = {
        "Load": "load_time_mean",
        "Loaded Travel": "loaded_haul_time_mean",
        "Wait (Shovel)": "wait_time_mean",
        "Dump": "unload_time_mean",
        "Empty Travel": "empty_haul_time_mean",
        "Empty Wait (Backtrack)": "empty_wait_time_mean"
    }
    column_map = {
        "Load": ["load_time", "Load Time"],
        "Loaded Travel": ["loaded_haul_time", "Loaded Travel Time", "loaded_travel_time"],
        "Wait (Shovel)": ["wait_time", "Wait Time", "Queue Wait"],
        "Dump": ["unload_time", "Dump Time", "Dumping Time"],
        "Empty Travel": ["empty_haul_time", "Empty Travel Time", "empty_travel_time"],
        "Empty Wait (Backtrack)": ["empty_wait_time", "Empty Wait Time", "empty_wait", "Truck_Laxity_Mins"],
    }
    
    cycle_times_df = pd.DataFrame(index=df.index)
    for target_name, candidates in column_map.items():
        if op_mode == "FORENSIC" and physics_summary and physics_keys[target_name] in physics_summary:
            cycle_times_df[target_name] = physics_summary[physics_keys[target_name]]
        else:
            matched_col = next((c for c in candidates if c in df.columns), None)
            if matched_col:
                cycle_times_df[target_name] = pd.to_numeric(df[matched_col], errors="coerce").fillna(0.0)
            else:
                cycle_times_df[target_name] = 0.0

    component_columns = list(cycle_times_df.columns)
    truck_day_df = pd.concat(
        [truck_series.rename("truck_id"), dump_day.rename("dump_day"), cycle_times_df],
        axis=1,
    ).dropna(subset=["truck_id", "dump_day"])

    if truck_day_df.empty:
        return pd.Series(dtype=float), {"truck_days": 0, "valid_days": 0, "excluded_days": 0, "clipped_days": 0}

    truck_day_df[component_columns] = truck_day_df[component_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    daily_totals = truck_day_df.groupby(["truck_id", "dump_day"], dropna=True)[component_columns].sum()

    if daily_totals.empty:
        return pd.Series(dtype=float), {"truck_days": 0, "valid_days": 0, "excluded_days": 0, "clipped_days": 0}

    observed_minutes = daily_totals.sum(axis=1)
    valid_mask = observed_minutes <= (24 * 60)
    valid_daily_totals = daily_totals.loc[valid_mask].copy()

    if valid_daily_totals.empty:
        return pd.Series(dtype=float), {
            "truck_days": int(len(daily_totals)),
            "valid_days": 0,
            "excluded_days": int((~valid_mask).sum()),
            "clipped_days": 0,
        }

    day_truck_counts = valid_daily_totals.reset_index().groupby("dump_day")["truck_id"].nunique()
    truck_counts_for_rows = valid_daily_totals.index.get_level_values("dump_day").map(day_truck_counts).astype(float)

    available_untracked = (24 * 60) - valid_daily_totals.sum(axis=1)
    inputs = {**DEFAULT_UNTRACKED_TIME_INPUTS, **(untracked_inputs or {})}

    diesel_fill_minutes = max(0.0, float(inputs.get("diesel_fill_minutes", 0.0)))
    blasting_minutes = max(0.0, float(inputs.get("blasting_minutes", 0.0)))
    breakfast_minutes = max(0.0, float(inputs.get("breakfast_minutes", 0.0)))
    breakfast_trucks = max(0.0, float(inputs.get("breakfast_trucks", 0.0)))

    configured_untracked = pd.DataFrame(index=valid_daily_totals.index)
    configured_untracked["Diesel Filling"] = diesel_fill_minutes
    configured_untracked["Blasting Time"] = blasting_minutes
    if breakfast_minutes > 0 and breakfast_trucks > 0:
        configured_untracked["Breakfast Break"] = (
            breakfast_minutes * np.minimum(truck_counts_for_rows, breakfast_trucks) / truck_counts_for_rows
        )
    else:
        configured_untracked["Breakfast Break"] = 0.0

    configured_total = configured_untracked.sum(axis=1)
    clipped_mask = configured_total > available_untracked
    scale = pd.Series(1.0, index=valid_daily_totals.index, dtype=float)
    scale.loc[clipped_mask] = (
        available_untracked.loc[clipped_mask] / configured_total.loc[clipped_mask].replace(0.0, np.nan)
    )
    scale = scale.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0, upper=1.0)
    configured_untracked = configured_untracked.mul(scale, axis=0)

    valid_daily_totals = pd.concat([valid_daily_totals, configured_untracked], axis=1)
    valid_daily_totals["Remaining Untracked Time"] = (24 * 60) - valid_daily_totals.sum(axis=1)

    return valid_daily_totals.mean(), {
        "truck_days": int(len(daily_totals)),
        "valid_days": int(valid_mask.sum()),
        "excluded_days": int((~valid_mask).sum()),
        "clipped_days": int(clipped_mask.sum()),
        "avg_trucks_per_day": float(day_truck_counts.mean()) if not day_truck_counts.empty else 0.0,
    }


def build_elastic_parameter_series(df: pd.DataFrame) -> dict[str, pd.Series]:
    elastic_map: dict[str, pd.Series] = {}

    loaded_speed_col = _resolve_first_available_column(df, ["speed", "Loaded Speed Av.", "Loaded Speed Avg", "Loaded_speed_Avg"])
    if loaded_speed_col is not None:
        loaded_speed_series = pd.to_numeric(df[loaded_speed_col], errors="coerce")
        if loaded_speed_series.notna().any():
            elastic_map["Loaded Speed"] = loaded_speed_series

    load_col = _resolve_first_available_column(df, ["load_time", "Load Time", "Load_Time"])
    if load_col is not None:
        load_series = pd.to_numeric(df[load_col], errors="coerce")
        if load_series.notna().any():
            elastic_map["Load Time"] = load_series

    dump_col = _resolve_first_available_column(df, ["unload_time", "Dumping_Time", "Dumping Time", "Dumping Time (min)"])
    if dump_col is not None:
        dump_series = pd.to_numeric(df[dump_col], errors="coerce")
        if dump_series.notna().any():
            elastic_map["Dump Time"] = dump_series

    empty_speed_col = _resolve_first_available_column(
        df,
        ["empty_speed", "Empty_Speed_Avg", "Empty Speed Avg", "Empty Speed Av.", "Empty Speed Av"],
    )
    if empty_speed_col is not None:
        empty_speed_series = pd.to_numeric(df[empty_speed_col], errors="coerce")
        if empty_speed_series.notna().any():
            elastic_map["Empty Travel Speed"] = empty_speed_series

    if "payload" in df.columns:
        payload_series = pd.to_numeric(df["payload"], errors="coerce")
        if payload_series.notna().any():
            elastic_map["Payload"] = payload_series

    if "cycle_time" in df.columns:
        untracked_series = pd.to_numeric(df["cycle_time"], errors="coerce").fillna(0.0)
        for candidate in [
            "load_time", "loaded_travel_time", "wait_time", "unload_time",
            "empty_haul_time", "idle_time", "Loaded_Stop_Time", "Loaded Stop Time",
        ]:
            if candidate in df.columns:
                untracked_series = untracked_series - pd.to_numeric(df[candidate], errors="coerce").fillna(0.0)
        untracked_series = untracked_series.clip(lower=0.0)
        if untracked_series.notna().any():
            elastic_map["Untracked Time"] = untracked_series

    return elastic_map


# build_markov_transition_model and _build_queue_state_series
# are imported from haulage_optimization_engine


def render_styled_loss_ledger(ledger: pd.DataFrame) -> None:
    """v5.09: Styled Loss Ledger table - simple reliable version."""
    if ledger.empty:
        st.info("No loss data available.")
        return

    # Create display dataframe without technical columns
    display_df = ledger[['component', 'unit', 'elasticity', 'mins_per_cycle', 'fleet_total_minutes', 'tph_equivalent_loss']].copy()

    # Ensure fleet_total_minutes is integer
    display_df['fleet_total_minutes'] = display_df['fleet_total_minutes'].round().astype(int)

    # Simple display - just use st.dataframe with a note about fuel
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def render_forensic_table(df: pd.DataFrame, baseline_tph: float, physics_summary: dict = None, op_mode: str = "BASELINE") -> None:
    """v5.08: Forensic contrast with physics_summary support."""
    if op_mode == "FORENSIC" and physics_summary:
        payload_available = 'payload_mean' in physics_summary
        cycle_available = 'cycle_time_mean' in physics_summary
    else:
        payload_available = "payload" in df.columns
        cycle_available = "cycle_time" in df.columns

    tph_col = "throughput" if "throughput" in df.columns else None
    if tph_col is None and payload_available and cycle_available:
        if op_mode == "FORENSIC" and physics_summary:
            payload_mean = physics_summary.get('payload_mean', 80.0)
            cycle_mean = physics_summary.get('cycle_time_mean', 30.0)
            tph_col = "_computed_tph"
            df = df.copy()
            df[tph_col] = payload_mean / (cycle_mean / 60.0)
        else:
            tph_calc = pd.to_numeric(df["payload"], errors="coerce") / (
                pd.to_numeric(df["cycle_time"], errors="coerce").replace(0, np.nan) / 60.0
            )
            tph_col = "_computed_tph"
            df = df.copy()
            df[tph_col] = tph_calc

    if tph_col is None:
        st.info("Cannot build forensic table: no throughput column or payload/cycle_time data.")
        return

    superior = df[df[tph_col] > baseline_tph]
    normal = df[df[tph_col] <= baseline_tph]

    if superior.empty and normal.empty:
        st.info("Not enough data for forensic comparison.")
        return

    metric_map = {
        "Payload": "payload",
        "Empty Speed": "empty_haul_speed",
        "Load Time": "load_time",
        "Wait Time": "wait_time",
    }

    rows = []
    for label, col in metric_map.items():
        if col not in df.columns:
            if op_mode == "FORENSIC" and physics_summary and label in ["Payload", "Empty Speed"]:
                summary_key = f"{col.replace('empty_haul_', '')}_mean" if 'empty_haul_' in col else f"{col}_mean"
                if summary_key in physics_summary:
                    rows.append({
                        "Metric": label,
                        "Superior Cycles (Target)": round(physics_summary[summary_key], 3),
                        "Baseline (Current)": round(physics_summary[summary_key], 3),
                    })
            continue
        sup_val = float(pd.to_numeric(superior[col], errors="coerce").mean()) if not superior.empty else np.nan
        norm_val = float(pd.to_numeric(normal[col], errors="coerce").mean()) if not normal.empty else np.nan
        rows.append({
            "Metric": label,
            "Superior Cycles (Target)": round(sup_val, 3) if not pd.isna(sup_val) else 0.0,
            "Baseline (Current)": round(norm_val, 3) if not pd.isna(norm_val) else 0.0,
        })

    if rows:
        st.table(pd.DataFrame(rows))


def render_risk_lights(prob_value: float) -> None:
    """Markov cascade risk traffic lights."""
    prob = float(prob_value)
    if prob > 0.7:
        st.error("HIGH CONGESTION RISK (CASCADE)")
    elif prob > 0.4:
        st.warning("MODERATE BUNCHING RISK")
    else:
        st.success("STABLE FLOW")


def write_exports(output_dir: Path, ledger: pd.DataFrame, action_plan: pd.DataFrame, summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(output_dir / "kinetic_forensic_ledger_v8.0.csv", index=False)
    action_plan.to_csv(output_dir / "kinetic_forensic_action_plan_v8.0.csv", index=False)
    with open(output_dir / "kinetic_forensic_summary_v8.0.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)


def write_report_bundle(
    output_dir: Path,
    df: pd.DataFrame,
    snap: dict[str, Any],
    ledger: pd.DataFrame,
    action_plan: pd.DataFrame,
    summary: dict[str, Any],
    op_mode: str,
    source_db: str,
) -> list[str]:
    """Write the full dashboard report set automatically on every Load/Refresh.

    Every value comes from data already computed from the loaded database - nothing
    is invented. Missing values stay missing (e.g. shovels = None when unknown).
    Returns the list of file names actually written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _try(name: str, fn) -> None:
        try:
            fn()
            written.append(name)
        except Exception:
            pass

    _try(
        "kinetic_forensic_ledger_v8.0.csv",
        lambda: ledger.to_csv(output_dir / "kinetic_forensic_ledger_v8.0.csv", index=False),
    )
    _try(
        "kinetic_forensic_action_plan_v8.0.csv",
        lambda: action_plan.to_csv(output_dir / "kinetic_forensic_action_plan_v8.0.csv", index=False),
    )
    _try(
        "kinetic_forensic_summary_v8.0.json",
        lambda: (output_dir / "kinetic_forensic_summary_v8.0.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        ),
    )

    def _fleet_summary() -> None:
        shovels = snap.get("shovels")
        row = {
            "source_db": Path(source_db).name if source_db else None,
            "op_mode": op_mode,
            "cycles": int(snap.get("cycles", 0)),
            "trucks": int(snap.get("trucks", 0)),
            "shovels": int(shovels) if shovels is not None else None,
            "baseline_tph": round(float(snap.get("baseline_tph", 0.0)), 2),
            "avg_payload_t": round(float(snap.get("avg_payload", 0.0)), 2),
            "avg_cycle_min": round(float(snap.get("avg_cycle", 0.0)), 2),
            "avg_wait_min": round(float(snap.get("avg_wait", 0.0)), 2),
            "avg_idle_min": round(float(snap.get("avg_idle", 0.0)), 2),
            "total_ton_moved": round(float(snap.get("total_ton_moved", 0.0)), 2),
            "operational_hours": round(float(snap.get("operational_hours", 0.0)), 2),
        }
        pd.DataFrame([row]).to_csv(output_dir / "fleet_summary.csv", index=False)

    _try("fleet_summary.csv", _fleet_summary)

    # Manifest is written last so it reflects the files that actually succeeded.
    try:
        manifest = {
            "generated_at": datetime.now().isoformat(),
            "source_db": str(source_db),
            "op_mode": op_mode,
            "files": list(written) + ["report_manifest.json"],
        }
        (output_dir / "report_manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
        written.append("report_manifest.json")
    except Exception:
        pass

    return written


def build_reports_zip(output_dir: str | Path, filenames: list[str]) -> bytes | None:
    """Return a ZIP archive of the report files on disk, or None if none exist.

    Used by the "Download all reports (ZIP)" button. The native "Browse Output
    Folder" dialog cannot open on a remote/cloud server (it would need a desktop
    on the host), so a browser download is the reliable way for a visitor to save
    the reports to their own computer.
    """
    if not filenames:
        return None
    base = Path(output_dir)
    buf = io.BytesIO()
    added = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in filenames:
            fp = base / name
            if fp.exists():
                zf.write(fp, arcname=name)
                added += 1
    return buf.getvalue() if added else None


def build_action_plan(df: pd.DataFrame) -> pd.DataFrame:
    """Per-shovel recovery actions derived only from measured columns."""
    actions = []
    if "shovel_id" in df.columns:
        for sid in sorted(pd.to_numeric(df["shovel_id"], errors="coerce").dropna().astype(int).unique().tolist()):
            if sid < 0:
                continue
            s_df = df[pd.to_numeric(df["shovel_id"], errors="coerce") == sid]
            leak = float(pd.to_numeric(s_df.get("Shovel_Leakage_Mins", pd.Series([0.0])), errors="coerce").mean())
            speed = float(pd.to_numeric(s_df.get("speed", pd.Series([20.0])), errors="coerce").mean())
            srv = float(pd.to_numeric(s_df.get("service_rate_tph", pd.Series([0.0])), errors="coerce").mean())
            if srv < 0:
                # -1 is the "never computed" sentinel, not a service rate.
                srv = 0.0
            qgrow = float(pd.to_numeric(s_df.get("queue_growth", pd.Series([0.0])), errors="coerce").mean())
            remedy = calculate_v5_prescription(leak, speed, srv)
            actions.append({
                "shovel_id": sid,
                "gap_mins": round(leak, 2),
                "queue_growth": round(qgrow, 3),
                "target_speed_kmh": remedy["prescribed_speed"],
                "payload_buffer_t": remedy["payload_buffer"],
                "safety": remedy["tkph_risk"],
                "action": remedy["action"],
            })
    action_df = pd.DataFrame(actions)
    if not action_df.empty:
        action_df = action_df.sort_values(["gap_mins", "queue_growth"], ascending=[False, False])
    return action_df


def build_summary(snap: dict, ledger: pd.DataFrame) -> dict[str, Any]:
    """Top-line summary built only from computed fleet values."""
    elastic_loss = (
        ledger[ledger["elasticity"] == "elastic"]
        if "elasticity" in ledger.columns and not ledger.empty
        else pd.DataFrame()
    )
    return {
        "timestamp": datetime.now().isoformat(),
        "baseline_tph": float(snap["baseline_tph"]),
        "cycles": int(snap["cycles"]),
        "trucks": int(snap["trucks"]),
        "shovels": int(snap["shovels"]) if snap["shovels"] is not None else None,
        "total_ton_moved": float(snap["total_ton_moved"]),
        "operational_hours": float(snap["operational_hours"]),
        "elastic_minutes": float(elastic_loss["fleet_total_minutes"].sum()) if not elastic_loss.empty else 0.0,
        "elastic_tph_loss": float(elastic_loss["tph_equivalent_loss"].sum()) if not elastic_loss.empty else 0.0,
    }


def main() -> None:
    st.title("Komatsu HD785-7 Diagnostic & Recovery Console (v8.02)")
    st.caption("BUILD 8.01: Fixed 24-Hour Truck-Day Breakdown (pd.concat fix) | Corrected Fuel Model | Kinetic Fuel-First Loss Ledger | Enhanced Display | Fuel Aggregation Analysis")

    st.sidebar.header("Control Panel")

    # Single database selector (v8.07): browse and pick a .db from YOUR system.
    # The browser opens the OS file picker and uploads the file to the server, so
    # this one control works on any machine. The old Dataset dropdown (server-side
    # V2/V3 files) was removed so there is only ONE way to choose the database.
    def _save_upload(uploaded, suffix_hint: str) -> str | None:
        try:
            suffix = Path(uploaded.name).suffix or suffix_hint
            fd, tmp_path = tempfile.mkstemp(prefix="fdr_upload_", suffix=suffix)
            with os.fdopen(fd, "wb") as fh:
                fh.write(uploaded.getbuffer())
            return tmp_path
        except Exception:
            return None

    db_upload = st.sidebar.file_uploader(
        "Database (.db) — browse and select from your system",
        type=["db", "sqlite", "sqlite3"],
        key="db_upload_v805",
        help=(
            "Opens your computer's file picker. The selected .db file is uploaded "
            "to the app and used as the single data source."
        ),
    )
    if db_upload is not None:
        sig = (db_upload.name, getattr(db_upload, "size", None))
        if st.session_state.get("_db_upload_sig") != sig:
            saved = _save_upload(db_upload, ".db")
            if saved:
                st.session_state["_db_upload_sig"] = sig
                st.session_state["_db_upload_path"] = saved
                st.session_state["db_path_widget"] = saved
                st.session_state["_db_display_name"] = db_upload.name
        if st.session_state.get("db_path_widget") == st.session_state.get("_db_upload_path"):
            st.sidebar.caption(f"Using database: {db_upload.name}")

    # The uploaded file is the ONLY database source (no dropdown, no path box).
    db_path_input = st.session_state.get("db_path_widget", "")
    if db_path_input:
        _db_name = st.session_state.get("_db_display_name") or Path(db_path_input).name
        st.sidebar.caption(f"Selected database: {_db_name}")
    else:
        st.sidebar.info("Select a .db file above to enable loading.")

    default_model = Path(__file__).parent / "models" / "tuned_xgb.json"
    if "model_path_widget" not in st.session_state and default_model.exists():
        st.session_state["model_path_widget"] = str(default_model)

    model_upload = st.sidebar.file_uploader(
        "Model (.json/.pkl) — optional",
        type=["json", "pkl", "model"],
        key="model_upload_v805",
        help="Defaults to the bundled tuned model. Upload a file to override it.",
    )
    if model_upload is not None:
        msig = (model_upload.name, getattr(model_upload, "size", None))
        if st.session_state.get("_model_upload_sig") != msig:
            saved_model = _save_upload(model_upload, ".json")
            if saved_model:
                st.session_state["_model_upload_sig"] = msig
                st.session_state["_model_upload_path"] = saved_model
                st.session_state["model_path_widget"] = saved_model
        if st.session_state.get("model_path_widget") == st.session_state.get("_model_upload_path"):
            st.sidebar.caption(f"Using model: {model_upload.name}")

    model_path_input = st.session_state.get("model_path_widget", "")
    if model_path_input:
        st.sidebar.caption(f"Selected model: {Path(model_path_input).name}")
    else:
        st.sidebar.caption("No model selected — model scoring disabled.")

    # Reports are written to the app's own output/ folder. The output path is no
    # longer shown in the sidebar; visitors get the files via the ZIP download.
    output_dir_input = str(Path(__file__).parent / "output")

    st.sidebar.markdown("---")
    st.sidebar.header("OPERATION MODE")
    ui_mode = st.sidebar.radio(
        "Select Dashboard Focus:",
        ["BASELINE (Production)", "FORENSIC (Behavior)"],
        help="BASELINE: Physics/Tonnage focus | FORENSIC: Markov/Sync/Behavior focus"
    )
    op_mode = "FORENSIC" if "FORENSIC" in ui_mode else "BASELINE"

    load_clicked = st.sidebar.button(
        "Load / Refresh", type="primary", disabled=not db_path_input
    )
    if not db_path_input:
        st.sidebar.caption("Load is disabled until a database is selected above.")

    if load_clicked:
        try:
            df = load_data(db_path_input)
            model = None
            if model_path_input and os.path.exists(model_path_input):
                try:
                    model = load_model(model_path_input)
                    st.session_state.pop("_model_load_error", None)
                except Exception as _model_err:
                    # A model problem (e.g. a missing optional dependency) must never
                    # block the data load. Continue without a model: throughput then
                    # falls back to the measured cycle identity.
                    st.session_state["_model_load_error"] = str(_model_err)
                    model = None

            df_aligned = df
            physics_summary = {}

            if op_mode == "FORENSIC":
                physics_cols_to_sum = [
                    'payload', 'cycle_time', 'total_cycle_time',
                    'idle_time', 'speed', 'loaded_distance', 'empty_distance',
                    'empty_speed_max', 'efficiency_gap_percent', 'theoretical_time_min',
                    'fuel_waste_liters', 'load_time', 'unload_time', 'wait_time',
                    'empty_haul_time', 'loaded_haul_time', 'empty_wait_time'
                ]
                for col in physics_cols_to_sum:
                    if col in df.columns:
                        physics_summary[f'{col}_mean'] = float(pd.to_numeric(df[col], errors="coerce").mean())
                        physics_summary[f'{col}_sum'] = float(pd.to_numeric(df[col], errors="coerce").sum())
                st.session_state['physics_summary'] = physics_summary
            else:
                st.session_state['physics_summary'] = None

            if model is not None:
                # v8.03: check the contract BEFORE calling the handshake, so a missing
                # feature produces a precise notice instead of a CRITICAL MISMATCH.
                model_features = _feature_names_from_model(model, df)
                missing_features = missing_model_features(df, model_features)

                if missing_features:
                    st.session_state["df"] = df
                    st.session_state["aligned"] = False
                    st.session_state["model_missing_features"] = missing_features
                else:
                    try:
                        df_aligned = perform_forensic_handshake(
                            df=df,
                            model_features=model_features,
                            intent=op_mode
                        )

                        ui_essential_ids = ['truck_id', 'shovel_id', 'timestamp']
                        ui_cycle_cols = ['load_time', 'unload_time', 'wait_time', 'empty_wait_time',
                                        'loaded_haul_time', 'empty_haul_time']
                        ui_physics_cols = ['payload', 'cycle_time', 'total_cycle_time', 'speed',
                                          'idle_time', 'loaded_distance', 'empty_distance']

                        for col in (ui_essential_ids + ui_cycle_cols + ui_physics_cols):
                            if col in df.columns:
                                should_inject = (
                                    col in ui_essential_ids or
                                    op_mode == "BASELINE"
                                )
                                if should_inject:
                                    df_aligned[col] = df[col]

                        st.session_state["df"] = df_aligned
                        st.session_state["aligned"] = True
                        st.session_state["model_missing_features"] = []
                    except Exception as e:
                        st.session_state["df"] = df
                        st.session_state["aligned"] = False
                        st.session_state["model_missing_features"] = []
                        st.warning(f"Handshake skipped: {e}")
            else:
                st.session_state["df"] = df
                st.session_state["aligned"] = False
                st.session_state["model_missing_features"] = []

            st.session_state["model"] = model
            st.session_state["op_mode"] = op_mode

            if 'physics_summary' not in st.session_state:
                physics_summary = {}
                physics_cols_to_sum = [
                    'payload', 'cycle_time', 'total_cycle_time',
                    'idle_time', 'speed', 'loaded_distance', 'empty_distance',
                    'empty_speed_max', 'efficiency_gap_percent', 'theoretical_time_min',
                    'fuel_waste_liters', 'load_time', 'unload_time', 'wait_time',
                    'empty_haul_time', 'loaded_haul_time', 'empty_wait_time'
                ]
                for col in physics_cols_to_sum:
                    if col in df.columns:
                        physics_summary[f'{col}_mean'] = float(pd.to_numeric(df[col], errors="coerce").mean())
                        physics_summary[f'{col}_sum'] = float(pd.to_numeric(df[col], errors="coerce").sum())
                st.session_state['physics_summary'] = physics_summary

            # Cache heavy computations in session state after Load/Refresh.
            # This runs even when no model is available: predict_tph() then uses the
            # measured cycle identity instead of a model prediction.
            physics_summary = st.session_state.get('physics_summary')
            if df is not None:
                with st.spinner("Computing TPH predictions..."):
                    tph_series = predict_tph(model, df)
                    df["predicted_tph"] = pd.to_numeric(tph_series, errors="coerce").fillna(0.0)
                    st.session_state["predicted_tph"] = df["predicted_tph"].copy()

                with st.spinner("Computing fleet snapshot..."):
                    snap = fleet_snapshot(df, tph_series, op_mode=op_mode, physics_summary=physics_summary)
                    st.session_state["snap"] = snap

                baseline_tph = df["throughput"].mean() if "throughput" in df.columns else float(tph_series.mean())
                st.session_state["baseline_tph"] = baseline_tph

                with st.spinner("Building loss ledger..."):
                    ledger = build_loss_ledger(df, baseline_tph, physics_summary, op_mode)
                    st.session_state["ledger"] = ledger

                # v8.08: save the full report bundle to the output folder chosen in
                # the sidebar, automatically on Load/Refresh - no manual download.
                try:
                    _df_for_reports = st.session_state.get("df", df)
                    _out_dir = Path(output_dir_input) if output_dir_input else Path.cwd()
                    _action_df = build_action_plan(_df_for_reports)
                    _summary = build_summary(snap, ledger)
                    _written = write_report_bundle(
                        _out_dir, _df_for_reports, snap, ledger, _action_df, _summary,
                        op_mode, db_path_input,
                    )
                    st.session_state["_reports_written"] = _written
                    st.session_state["_reports_dir"] = str(_out_dir)
                    st.session_state.pop("_reports_error", None)
                    st.success(
                        f"Reports saved automatically to: {_out_dir}  ({len(_written)} files)"
                    )
                except Exception as _e:
                    st.session_state["_reports_error"] = str(_e)
                    st.warning(f"Report auto-save failed: {_e}")

            st.session_state.pop("advanced_sim_result", None)
            st.session_state["_load_seq"] = st.session_state.get("_load_seq", 0) + 1
            st.success(f"Data loaded (Mode: {op_mode})")
        except Exception as e:
            st.error(f"Load failed: {e}")

    # Reports are written automatically on Load/Refresh. Offer them as a single ZIP
    # download. This replaces the native "Browse Output Folder" button, which cannot
    # open on a remote/cloud server (it would need a desktop on the host machine).
    _zip_bytes = build_reports_zip(
        st.session_state.get("_reports_dir") or output_dir_input,
        st.session_state.get("_reports_written") or [],
    )
    st.sidebar.download_button(
        "Download all reports (ZIP)",
        data=_zip_bytes or b"",
        file_name="fdr_reports.zip",
        mime="application/zip",
        key="sidebar_reports_zip",
        disabled=_zip_bytes is None,
        use_container_width=True,
        help=(
            "Load a database first; the reports are generated automatically, "
            "then this button downloads all of them in one ZIP file."
            if _zip_bytes is None
            else "Download all generated reports in one ZIP file."
        ),
    )

    # v8.03: model-status banner. Kept outside the Load/Refresh handler so it is
    # persistent across tab switches and reruns, not transient to the click.
    missing_feats = st.session_state.get("model_missing_features") or []
    if missing_feats:
        st.info(
            "**Model not applied.** This database does not contain: "
            + ", ".join(f"`{f}`" for f in missing_feats)
            + ". Throughput is therefore computed from the cycle identity "
            "(`payload × 60 / total_cycle_time`), not from a model prediction. "
            "The model predates this database schema and must be retrained before "
            "its output can be shown."
        )

    model_err = st.session_state.get("_model_load_error")
    if model_err:
        st.warning(
            "**Model not applied.** The prediction model could not be loaded: "
            f"{model_err}. Throughput is computed from the cycle identity "
            "(`payload × 60 / total_cycle_time`)."
        )

    if "df" not in st.session_state:
        st.info("Load data from sidebar to start diagnostics.")
        return

    df = st.session_state["df"].copy()
    model = st.session_state.get("model")
    op_mode = st.session_state.get("op_mode", "BASELINE")

    # Read cached heavy computations — only recomputed on Load/Refresh
    df["predicted_tph"] = st.session_state.get("predicted_tph", pd.Series(0.0, index=df.index))
    snap = st.session_state.get("snap", {})
    baseline_tph = st.session_state.get("baseline_tph", 100.0)
    ledger = st.session_state.get("ledger", pd.DataFrame())

    if "throughput" in df.columns:
        site_benchmark_tph = float(df["throughput"].quantile(0.9))
    elif "predicted_tph" in df.columns:
        site_benchmark_tph = float(df["predicted_tph"].quantile(0.9))
    else:
        physics_summary = st.session_state.get('physics_summary', {})
        payload_mean = physics_summary.get('payload_mean', pd.to_numeric(df.get("payload", pd.Series([100.0])), errors="coerce").mean())
        cycle_mean = physics_summary.get('cycle_time_mean', pd.to_numeric(df.get("cycle_time", pd.Series([30.0])), errors="coerce").mean())
        site_benchmark_tph = (payload_mean / cycle_mean * 60.0) if cycle_mean > 0 else 1000.0

    physics_summary = st.session_state.get('physics_summary')
    action_df = pd.DataFrame()

    tab_truth, tab_loss, tab_recover, tab_markov, tab_safety = st.tabs(
        ["Operational Truth", "Loss Ledger", "Recovery Simulator", "Queue Transition Model", "Safety & Export"]
    )

    with tab_truth:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Cycles", f"{snap['cycles']:,}")
        t2.metric("Trucks", f"{snap['trucks']:,}")
        shovel_n = snap["shovels"]
        t3.metric(
            "Shovels",
            f"{shovel_n:,}" if shovel_n is not None else "n/a",
            help=(
                "Distinct Shovel IDs in the file."
                if shovel_n is not None
                else "Not available: this file carries no Shovel ID "
                     "(every row is the -1 placeholder). Select the V3 synthetic "
                     "dataset in the sidebar to preview the shovel-wise views."
            ),
        )
        t4.metric("Baseline TPH", f"{snap['baseline_tph']:.2f}")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Avg Cycle (min)", f"{snap['avg_cycle']:.2f}")
        b2.metric("Avg Payload (t)", f"{snap['avg_payload']:.2f}")
        b3.metric("Total Ton Moved", f"{snap['total_ton_moved']:,.0f} t")
        b4.metric("Operational Hours", f"{snap['operational_hours']:,.0f} hrs")

        if "Event_Timestamp" in df.columns:
            ts = _safe_datetime_series(df["Event_Timestamp"], df.index)
            hourly = pd.DataFrame({"ts": ts, "tph": df["predicted_tph"]}).dropna()
            if not hourly.empty:
                hourly["hour"] = hourly["ts"].dt.floor("h")
                trend = hourly.groupby("hour", as_index=False)["tph"].mean()
                fig = px.line(trend, x="hour", y="tph", title="Throughput Trend (hourly)")
                fig.add_hline(
                    y=float(snap["baseline_tph"]),
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Baseline TPH {snap['baseline_tph']:.2f}",
                )
                st.plotly_chart(fig, use_container_width=True)

        if op_mode == "FORENSIC" and physics_summary:
            payload_data_available = 'payload_mean' in physics_summary
            cycle_data_available = 'cycle_time_mean' in physics_summary
        else:
            payload_data_available = "payload" in df.columns
            cycle_data_available = "cycle_time" in df.columns

        if payload_data_available and cycle_data_available:
            if op_mode == "FORENSIC" and physics_summary:
                payload_vals = pd.Series([physics_summary['payload_mean']] * len(df), index=df.index)
                cycle_vals = pd.Series([physics_summary['cycle_time_mean']] * len(df), index=df.index)
            else:
                payload_vals = pd.to_numeric(df["payload"], errors="coerce")
                cycle_vals = pd.to_numeric(df["cycle_time"], errors="coerce")

            trip_tph = payload_vals / (cycle_vals.replace(0, np.nan) / 60.0)
            trip_tph = trip_tph.replace([np.inf, -np.inf], np.nan).dropna()

            if not trip_tph.empty:
                baseline = float(snap["baseline_tph"])
                above = trip_tph[trip_tph > baseline]
                below = trip_tph[trip_tph <= baseline]

                if op_mode == "FORENSIC" and physics_summary:
                    payload_sum = physics_summary.get('payload_sum', 0.0)
                    above_payload_total = payload_sum * (len(above) / len(trip_tph)) if len(trip_tph) > 0 else 0.0
                    below_payload_total = payload_sum * (len(below) / len(trip_tph)) if len(trip_tph) > 0 else 0.0
                else:
                    payload_series = pd.to_numeric(df["payload"], errors="coerce").fillna(0.0)
                    above_payload_total = float(payload_series.loc[above.index].sum()) if len(above) else 0.0
                    below_payload_total = float(payload_series.loc[below.index].sum()) if len(below) else 0.0

                above_excess_tph_total = float((above - baseline).sum()) if len(above) else 0.0

                st.markdown("**Trips vs Baseline TPH**")
                bs1, bs2, bs3 = st.columns(3)
                bs1.metric("Trips Above Baseline", f"{len(above):,}")
                bs2.metric("Trips Below Baseline", f"{len(below):,}")
                bs3.metric("Total Trips", f"{len(trip_tph):,}")

                bs4, bs5 = st.columns(2)
                bs4.metric(
                    "Above Baseline Payload (Total / Avg TPH)",
                    f"{above_payload_total:,.0f} t / {above.mean() if len(above) else 0.0:.2f}",
                )
                bs5.metric(
                    "Below Baseline Payload (Total / Avg TPH)",
                    f"{below_payload_total:,.0f} t / {below.mean() if len(below) else 0.0:.2f}",
                )
                st.caption(f"Excess above baseline (sum of trip TPH - baseline): {above_excess_tph_total:,.2f}")

                st.markdown("**Above-Baseline Cut & Recovery Simulator**")
                cut_pct = st.select_slider(
                    "Cut trigger above baseline (%)",
                    options=[0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100],
                    value=10,
                    key="baseline_cut_pct_v508",
                )
                if cut_pct == 100:
                    st.caption("At 100%, all trips above baseline are forced to baseline TPH.")
                else:
                    st.caption(f"Trips with TPH > baseline + {cut_pct}% are forced to baseline TPH; trip count stays unchanged.")

                threshold_tph = baseline if cut_pct == 100 else baseline * (1 + cut_pct / 100.0)
                affected_mask = trip_tph > threshold_tph
                reduced_tph = trip_tph.copy()
                reduced_tph.loc[affected_mask] = baseline
                cut_tph_series = (trip_tph - reduced_tph).clip(lower=0.0)

                cycle_series = pd.to_numeric(df.loc[trip_tph.index, "cycle_time"], errors="coerce").replace(0, np.nan)
                cut_payload_series = cut_tph_series * (cycle_series / 60.0)

                operational_hours = max(float(snap.get("operational_hours", 0.0)), 1e-6)
                total_cut_ton = float(cut_payload_series.sum())
                extra_ton_cut_per_hour = total_cut_ton / operational_hours

                if op_mode == "FORENSIC" and physics_summary:
                    avg_cycle = physics_summary.get('cycle_time_mean', 30.0)
                    payload_avg = physics_summary.get('payload_mean', 80.0)
                    idle_avg = physics_summary.get('idle_time_mean', 5.0)
                    cycle_avg = avg_cycle
                else:
                    avg_cycle = float(pd.to_numeric(df["cycle_time"], errors="coerce").replace(0, np.nan).mean())
                    payload_avg = float(pd.to_numeric(df["payload"], errors="coerce").mean())
                    idle_avg = float(pd.to_numeric(df.get("idle_time", pd.Series([0.0])), errors="coerce").mean())
                    cycle_avg = float(pd.to_numeric(df.get("cycle_time", pd.Series([0.0])), errors="coerce").mean())

                load_avg = float(pd.to_numeric(df.get("load_time", pd.Series([0.0])), errors="coerce").mean())
                dump_avg = float(pd.to_numeric(df.get("unload_time", pd.Series([0.0])), errors="coerce").mean())
                wait_avg = float(pd.to_numeric(df.get("wait_time", pd.Series([0.0])), errors="coerce").mean())
                empty_avg = float(pd.to_numeric(df.get("empty_haul_time", pd.Series([0.0])), errors="coerce").mean())

                per_ton_load = (load_avg / payload_avg) if payload_avg > 0 else 0.0
                per_ton_dump = (dump_avg / payload_avg) if payload_avg > 0 else 0.0
                per_ton_idle = (idle_avg / payload_avg) if payload_avg > 0 else 0.0
                per_ton_wait = (wait_avg / payload_avg) if payload_avg > 0 else 0.0
                per_ton_empty = (empty_avg / payload_avg) if payload_avg > 0 else 0.0

                saved_load_total_min = float((cut_payload_series * per_ton_load).sum())
                saved_dump_total_min = float((cut_payload_series * per_ton_dump).sum())
                saved_idle_total_min = float((cut_payload_series * per_ton_idle).sum())
                saved_wait_total_min = float((cut_payload_series * per_ton_wait).sum())
                saved_empty_total_min = float((cut_payload_series * per_ton_empty).sum())

                affected_count = int(affected_mask.sum())
                saved_load_min_trip = saved_load_total_min / max(affected_count, 1)
                saved_dump_min_trip = saved_dump_total_min / max(affected_count, 1)
                saved_other_min_trip = (
                    (saved_idle_total_min + saved_wait_total_min + saved_empty_total_min) / max(affected_count, 1)
                )

                saved_total_min = (
                    saved_load_total_min + saved_dump_total_min + saved_idle_total_min
                    + saved_wait_total_min + saved_empty_total_min
                )
                saved_total_min_hour = saved_total_min / operational_hours
                extra_trips_per_hour = (saved_total_min_hour / cycle_avg) if cycle_avg > 0 else 0.0
                total_extra_trips = extra_trips_per_hour * operational_hours
                baseline_payload_trip = baseline * (cycle_avg / 60.0) if cycle_avg > 0 else payload_avg
                production_gain_tph = extra_trips_per_hour * baseline_payload_trip
                net_tph_change = production_gain_tph - extra_ton_cut_per_hour

                cs1, cs2, cs3, cs4 = st.columns(4)
                cs1.metric("Cut Extra Ton/hr", f"{extra_ton_cut_per_hour:.2f} t/h")
                cs2.metric("Time Saved/hr", f"{saved_total_min_hour:.2f} min")
                cs3.metric("Extra Trips/hr", f"{extra_trips_per_hour:.3f}")
                cs4.metric("Potential Production Gain", f"{production_gain_tph:.2f} t/h")

                cx1, cx2 = st.columns(2)
                cx1.metric("Affected Trips", f"{affected_count:,}")
                cx2.metric("Total Extra Trips", f"{total_extra_trips:.2f}")

                cl1, cl2, cl3, cl4 = st.columns(4)
                cl1.metric("Load Time Saved/trip", f"{saved_load_min_trip:.3f} min")
                cl2.metric("Dump Time Saved/trip", f"{saved_dump_min_trip:.3f} min")
                cl3.metric("Other Time Saved/trip", f"{saved_other_min_trip:.3f} min")
                cl4.metric("Net TPH Change", f"{net_tph_change:+.2f} t/h")

        breakdown_df, _ = build_operational_cycle_breakdown(df, physics_summary, op_mode)
        if not breakdown_df.empty:
            comp = breakdown_df.mean(numeric_only=True).fillna(0.0)
            fig_comp = px.bar(
                x=comp.index, y=comp.values,
                labels={"x": "Component", "y": "Minutes per Cycle"},
                title="Average Cycle Composition (minutes per cycle)",
            )
            st.plotly_chart(fig_comp, use_container_width=True)

            comp_pie = breakdown_df.mean(numeric_only=True).fillna(0.0)
            fig_pie_comp = px.pie(
                values=comp_pie.values, names=comp_pie.index, hole=0.4,
                title="Cycle Time Composition (proportional view)",
            )
            st.plotly_chart(fig_pie_comp, use_container_width=True)

        with st.expander("24-Hour Untracked Time Inputs", expanded=False):
            downtime_cols = st.columns(4)
            untracked_inputs = {
                "diesel_fill_minutes": downtime_cols[0].number_input(
                    "Diesel fill min / truck-day",
                    min_value=0.0,
                    value=float(st.session_state.get("mri_diesel_fill_minutes", DEFAULT_UNTRACKED_TIME_INPUTS["diesel_fill_minutes"])),
                    step=1.0, key="mri_diesel_fill_minutes",
                ),
                "blasting_minutes": downtime_cols[1].number_input(
                    "Blasting min / truck-day",
                    min_value=0.0,
                    value=float(st.session_state.get("mri_blasting_minutes", DEFAULT_UNTRACKED_TIME_INPUTS["blasting_minutes"])),
                    step=1.0, key="mri_blasting_minutes",
                ),
                "breakfast_minutes": downtime_cols[2].number_input(
                    "Breakfast duration min",
                    min_value=0.0,
                    value=float(st.session_state.get("mri_breakfast_minutes", DEFAULT_UNTRACKED_TIME_INPUTS["breakfast_minutes"])),
                    step=5.0, key="mri_breakfast_minutes",
                ),
                "breakfast_trucks": downtime_cols[3].number_input(
                    "Breakfast trucks affected",
                    min_value=0,
                    value=int(st.session_state.get("mri_breakfast_trucks", DEFAULT_UNTRACKED_TIME_INPUTS["breakfast_trucks"])),
                    step=1, key="mri_breakfast_trucks",
                ),
            }
            st.caption(
                "Breakfast loss is converted to average truck-day minutes using active trucks found for each day. "
                "Diesel filling and blasting are applied per truck-day."
            )

        pie_col1, pie_col2 = st.columns(2)
        with pie_col1:
            breakdown_df, breakdown_sources = build_operational_cycle_breakdown(df, physics_summary, op_mode)
            if not breakdown_df.empty:
                component_totals = breakdown_df.sum(numeric_only=True)
                total_minutes = float(component_totals.sum())
                total_hours = total_minutes / 60.0
                fig_full_cycle = px.pie(
                    values=component_totals.values, names=component_totals.index,
                    title=f"Full Cycle Time Breakdown (Total {total_hours:,.0f} truck-hours)",
                )
                st.plotly_chart(fig_full_cycle, use_container_width=True)

        with pie_col2:
            try:
                truck_day_breakdown, truck_day_meta = build_24_hour_truck_day_breakdown(df, untracked_inputs, physics_summary, op_mode)
            except Exception as _e:
                # One dirty date must never take down the whole dashboard.
                truck_day_breakdown = pd.Series(dtype=float)
                truck_day_meta = {"truck_days": 0, "valid_days": 0, "excluded_days": 0, "clipped_days": 0}
                st.caption(f"24-hour truck-day breakdown unavailable for this file: {_e}")
            if not truck_day_breakdown.empty:
                truck_day_breakdown = truck_day_breakdown[truck_day_breakdown > 0]
                fig_24h = px.pie(
                    values=truck_day_breakdown.values, names=truck_day_breakdown.index,
                    title="Average 24-Hour Truck-Day Breakdown (1,440 min)",
                )
                st.plotly_chart(fig_24h, use_container_width=True)

                valid_days = truck_day_meta.get("valid_days", 0)
                excluded_days = truck_day_meta.get("excluded_days", 0)
                clipped_days = truck_day_meta.get("clipped_days", 0)
                caption = f"Based on {valid_days:,} valid truck-days."
                if excluded_days:
                    caption += f" Excluded {excluded_days:,} truck-days with more than 1,440 observed stage minutes."
                if clipped_days:
                    caption += f" Configured downtime was clipped on {clipped_days:,} truck-days because it exceeded available untracked time."
                st.caption(caption)

        st.markdown("**Elastic vs Inelastic Parameters**")
        elastic_parameters = ["Load Time", "Dump Time", "Empty Travel Speed", "Payload"]
        inelastic_parameters = []
        if not truck_day_breakdown.empty:
            elastic_24h_labels = {"Load Time", "Dumping Time"}
            inelastic_parameters = [label for label in truck_day_breakdown.index.tolist() if label not in elastic_24h_labels]

        max_len = max(len(elastic_parameters), len(inelastic_parameters), 1)
        elastic_col = elastic_parameters + [""] * (max_len - len(elastic_parameters))
        inelastic_col = inelastic_parameters + [""] * (max_len - len(inelastic_parameters))
        parameter_table = pd.DataFrame(
            {"Elastic Parameter": elastic_col, "Inelastic Parameter": inelastic_col}
        )
        st.dataframe(parameter_table, use_container_width=True, hide_index=True)

    with tab_loss:
        st.subheader("Loss Ledger (Fuel-First Ordered)")

        # v5.09 DEBUG: Show actual df columns and fuel_waste_liters data
        st.caption(f"DF has {len(df)} rows, {len(df.columns)} cols")
        st.caption(f"'fuel_waste_liters' in df: {'fuel_waste_liters' in df.columns}")
        if 'fuel_waste_liters' in df.columns:
            fuel_sum = df['fuel_waste_liters'].sum()
            st.caption(f"fuel_waste_liters SUM: {fuel_sum:,.0f} L")

        # v5.09 FIX: Define elastic_loss for Loss tab
        elastic_loss = ledger[ledger["elasticity"] == "elastic"] if "elasticity" in ledger.columns and not ledger.empty else pd.DataFrame()

        # v5.09: Use styled ledger display
        render_styled_loss_ledger(ledger)

        # v5.09: Fuel summary metrics
        fuel_rows = ledger[ledger['unit'] == 'liters']
        if not fuel_rows.empty:
            total_fuel_lost = fuel_rows['fleet_total_minutes'].sum()
            st.markdown("### Fuel Loss Summary")
            f1, f2, f3 = st.columns(3)
            f1.metric("Total Fuel Lost", f"{total_fuel_lost:,.0f} L")
            avg_fuel_per_trip = total_fuel_lost / max(len(df), 1)
            f2.metric("Avg Fuel/Trip", f"{avg_fuel_per_trip:.2f} L")
            f3.metric("Trips Analyzed", f"{len(df):,}")

        # v5.09: Fuel aggregation analysis
        if 'fuel_waste_liters' in df.columns:
            with st.expander("Fuel Loss Analysis by Group", expanded=False):
                st.markdown("#### Fuel Lost by Shovel")
                if 'shovel_id' in df.columns:
                    shovel_numeric = pd.to_numeric(df['shovel_id'], errors='coerce')
                    if (shovel_numeric >= 0).any():
                        fuel_by_shovel = (
                            df[shovel_numeric >= 0]
                            .groupby('shovel_id')['fuel_waste_liters']
                            .sum()
                            .reset_index()
                        )
                        fuel_by_shovel.columns = ['Shovel ID', 'Total Fuel Lost (L)']
                        fuel_by_shovel = fuel_by_shovel.sort_values('Total Fuel Lost (L)', ascending=False)
                        st.dataframe(fuel_by_shovel, use_container_width=True, hide_index=True)

                        if not fuel_by_shovel.empty:
                            fig_shovel = px.bar(
                                fuel_by_shovel, x='Shovel ID', y='Total Fuel Lost (L)',
                                title="Fuel Loss by Shovel",
                                color='Total Fuel Lost (L)',
                                color_continuous_scale='Oranges'
                            )
                            st.plotly_chart(fig_shovel, use_container_width=True)
                    else:
                        # Every row is the -1 placeholder: there is no shovel to attribute to.
                        st.caption(
                            "No Shovel ID in this file - fuel cannot be attributed to a shovel."
                        )

                st.markdown("#### Fuel Lost by Truck")
                if 'truck_id' in df.columns:
                    fuel_by_truck = df.groupby('truck_id')['fuel_waste_liters'].sum().reset_index()
                    fuel_by_truck.columns = ['Truck ID', 'Total Fuel Lost (L)']
                    fuel_by_truck = fuel_by_truck.sort_values('Total Fuel Lost (L)', ascending=False).head(20)
                    st.dataframe(fuel_by_truck, use_container_width=True, hide_index=True)

                    if not fuel_by_truck.empty:
                        fig_truck = px.bar(
                            fuel_by_truck, x='Truck ID', y='Total Fuel Lost (L)',
                            title="Top 20 Trucks by Fuel Loss",
                            color='Total Fuel Lost (L)',
                            color_continuous_scale='Reds'
                        )
                        st.plotly_chart(fig_truck, use_container_width=True)

                st.markdown("#### Fuel Lost by Shift")
                if 'Event_Timestamp' in df.columns:
                    ts = _safe_datetime_series(df['Event_Timestamp'], df.index)
                    df_shifts = df.copy()
                    df_shifts['hour'] = ts.dt.hour

                    # Define shift bins: 8am-4pm, 4pm-12am, 12am-8am
                    # Handle wrap-around for night shift (12am-8am)
                    def get_shift(hour):
                        if 8 <= hour < 16:
                            return 'Morning Shift (08:00-16:00)'
                        elif 16 <= hour < 24:
                            return 'Second Shift (16:00-24:00)'
                        else:  # 0 <= hour < 8
                            return 'Night Shift (00:00-08:00)'

                    df_shifts['shift'] = df_shifts['hour'].apply(get_shift)
                    fuel_by_shift = df_shifts.groupby('shift')['fuel_waste_liters'].sum().reset_index()
                    fuel_by_shift.columns = ['Shift', 'Total Fuel Lost (L)']
                    st.dataframe(fuel_by_shift, use_container_width=True, hide_index=True)

                    if not fuel_by_shift.empty:
                        fig_shift = px.pie(
                            fuel_by_shift, values='Total Fuel Lost (L)', names='Shift',
                            title="Fuel Loss Distribution by Shift",
                            hole=0.4,
                            color_discrete_sequence=px.colors.qualitative.Set2
                        )
                        st.plotly_chart(fig_shift, use_container_width=True)

        # v5.09: Separate time and fuel distribution charts
        st.markdown("**Loss Distribution**")

        # Time-based losses only (exclude fuel)
        time_ledger = ledger[ledger['unit'] == 'min'].copy()
        if not time_ledger.empty:
            fig_pie_time = px.pie(
                time_ledger, values="fleet_total_minutes", names="component", hole=0.4,
                title="Time Loss Distribution by Component (minutes)",
            )
            st.plotly_chart(fig_pie_time, use_container_width=True)

        # Fuel-based losses only
        fuel_ledger = ledger[ledger['unit'] == 'liters'].copy()
        if not fuel_ledger.empty:
            fig_pie_fuel = px.pie(
                fuel_ledger, values="fleet_total_minutes", names="component", hole=0.4,
                title="Fuel Loss Distribution (liters)",
            )
            st.plotly_chart(fig_pie_fuel, use_container_width=True)

        analyzer = BottleneckAnalyzer(model=model)
        primary, metrics = analyzer.identify_primary_bottleneck(df)
        st.metric("Primary Bottleneck", primary.replace("_", " ").title())

        # Dispatch Efficiency Gap
        try:
            deg = OptimalTransportDispatcher().compute_efficiency_gap(df)
            if deg and deg.get("deg_pct") is not None:
                deg_color = "normal" if deg["deg_pct"] < 15 else ("inverse" if deg["deg_pct"] < 30 else "off")
                st.metric(
                    "Dispatch Efficiency Gap",
                    f"{deg['deg_pct']:.1f}%",
                    delta=f"{deg['n_shovels']} shovels" if deg["n_shovels"] else None,
                    delta_color=deg_color,
                    help=(
                        "Theoretical minimum-cost dispatch vs actual. "
                        "Lower % = actual dispatch closer to optimal."
                    ),
                )
        except Exception:
            pass
        if metrics:
            elastic_series_map = build_elastic_parameter_series(df)
            selectable_elastic = [
                label for label in ["Load Time", "Dump Time", "Loaded Speed", "Empty Travel Speed", "Payload"]
                if label in elastic_series_map
            ]
            if not selectable_elastic:
                selectable_elastic = list(elastic_series_map.keys())

            if selectable_elastic:
                selected_elastic = st.selectbox(
                    "Elastic parameter for cross-correlation table",
                    options=selectable_elastic,
                    index=0,
                    key="loss_correlation_elastic_selector",
                )
                selected_series = pd.to_numeric(elastic_series_map[selected_elastic], errors="coerce")

                diag_rows = []
                for m in metrics:
                    feature_col = str(m.feature)
                    if feature_col not in df.columns:
                        continue
                    feature_series = pd.to_numeric(df[feature_col], errors="coerce")
                    paired = pd.concat(
                        [selected_series.rename("selected"), feature_series.rename("feature")],
                        axis=1,
                    ).dropna()
                    if len(paired) >= 3:
                        spearman_sel = float(paired["selected"].corr(paired["feature"], method="spearman"))
                        pearson_sel = float(paired["selected"].corr(paired["feature"], method="pearson"))
                    else:
                        spearman_sel = np.nan
                        pearson_sel = np.nan

                    diag_rows.append(
                        {
                            "feature": feature_col,
                            "spearman_vs_primary": m.correlation,
                            "pearson_vs_primary": m.pearson,
                            f"spearman_vs_{selected_elastic.lower().replace(' ', '_')}": spearman_sel,
                            f"pearson_vs_{selected_elastic.lower().replace(' ', '_')}": pearson_sel,
                            "importance": m.importance,
                            "sample_size": int(len(paired)),
                        }
                    )

                diag = pd.DataFrame(diag_rows)
                if not diag.empty:
                    selected_spearman_col = f"spearman_vs_{selected_elastic.lower().replace(' ', '_')}"
                    diag = diag.reindex(diag[selected_spearman_col].abs().sort_values(ascending=False).index)
                st.dataframe(diag, use_container_width=True)
            else:
                st.info("No elastic parameters available for correlation in current dataset.")
        else:
            st.info("Bottleneck analyzer could not produce a ranked set with current data.")

        st.markdown("**Forensic Contrast: Superior vs Baseline Cycles**")
        render_forensic_table(df, float(snap["baseline_tph"]), physics_summary, op_mode)

    with tab_recover:
        st.subheader("Recovery Simulator (elastic levers only)")

        actions = []
        if "shovel_id" in df.columns:
            for sid in sorted(pd.to_numeric(df["shovel_id"], errors="coerce").dropna().astype(int).unique().tolist()):
                if sid < 0:
                    continue
                s_df = df[pd.to_numeric(df["shovel_id"], errors="coerce") == sid]
                leak = float(pd.to_numeric(s_df.get("Shovel_Leakage_Mins", pd.Series([0.0])), errors="coerce").mean())
                speed = float(pd.to_numeric(s_df.get("speed", pd.Series([20.0])), errors="coerce").mean())
                srv = float(pd.to_numeric(s_df.get("service_rate_tph", pd.Series([0.0])), errors="coerce").mean())
                if srv < 0:
                    # -1 is the "never computed" sentinel, not a service rate.
                    srv = 0.0
                qgrow = float(pd.to_numeric(s_df.get("queue_growth", pd.Series([0.0])), errors="coerce").mean())
                remedy = calculate_v5_prescription(leak, speed, srv)
                row_data = {
                    "shovel_id": sid,
                    "gap_mins": round(leak, 2),
                    "queue_growth": round(qgrow, 3),
                    "target_speed_kmh": remedy["prescribed_speed"],
                    "payload_buffer_t": remedy["payload_buffer"],
                    "safety": remedy["tkph_risk"],
                    "action": remedy["action"],
                }
                actions.append(row_data)

        action_df = pd.DataFrame(actions)
        if not action_df.empty:
            action_df = action_df.sort_values(["gap_mins", "queue_growth"], ascending=[False, False])
        st.dataframe(action_df, use_container_width=True)

        st.markdown("**What-if scenario (fleet level)**")
        cwa1, cwa2, cwa3 = st.columns(3)
        wait_reduction = cwa1.slider("Reduce wait_time (%)", 0, 60, 20, key="wait_reduce_v508")
        leakage_reduction = cwa2.slider("Reduce leakage (%)", 0, 80, 30, key="leakage_reduce_v508")
        payload_increase = cwa3.slider("Increase payload (%)", 0, 20, 5, key="payload_increase_v508")

        base_tph = float(snap["baseline_tph"])
        r1, r2 = st.columns(2)
        r1.metric("Baseline TPH", f"{base_tph:.2f}")

        if r2.button("Run Scenario", key="run_scenario_v508") or st.session_state.get("_last_scenario_result"):
            sim_df = df.copy()
            if "wait_time" in sim_df.columns:
                sim_df["wait_time"] = pd.to_numeric(sim_df["wait_time"], errors="coerce").fillna(0.0) * (1 - wait_reduction / 100.0)
            if "Shovel_Leakage_Mins" in sim_df.columns:
                sim_df["Shovel_Leakage_Mins"] = pd.to_numeric(sim_df["Shovel_Leakage_Mins"], errors="coerce").fillna(0.0) * (1 - leakage_reduction / 100.0)

            if "payload" not in sim_df.columns and "payload" in df.columns:
                sim_df["payload"] = df["payload"]
            if "payload" in sim_df.columns:
                base_payload = float(pd.to_numeric(df["payload"], errors="coerce").fillna(0.0).mean())
                sim_df["payload"] = pd.to_numeric(sim_df["payload"], errors="coerce").fillna(0.0) * (1 + payload_increase / 100.0)
                target_payload = float(pd.to_numeric(sim_df["payload"], errors="coerce").fillna(0.0).mean())
                if "load_time" in sim_df.columns:
                    jit = JITSimulator(model)
                    adj = jit.get_coupled_adjustments(base_payload, target_payload)
                    sim_df["load_time"] = pd.to_numeric(sim_df["load_time"], errors="coerce").fillna(0.0) + adj["added_load_time"]

            with st.spinner("Computing scenario..."):
                scenario_tph = float(predict_tph(model, sim_df).mean())
            uplift = scenario_tph - base_tph
            uplift_pct = (uplift / base_tph * 100.0) if base_tph > 0 else 0.0
            st.session_state["_last_scenario_result"] = {"tph": scenario_tph, "uplift": uplift, "pct": uplift_pct}

        last_result = st.session_state.get("_last_scenario_result")
        if last_result:
            r3, r4 = st.columns(2)
            r3.metric("Scenario TPH", f"{last_result['tph']:.2f}")
            r4.metric("Expected Uplift", f"{last_result['uplift']:.2f} ({last_result['pct']:.2f}%)")

        model_ready = model is not None and not (st.session_state.get("model_missing_features") or [])
        run_adv = st.checkbox(
            "Run Bayesian + Monte Carlo (optional)",
            key="run_bayesian_v508",
            disabled=not model_ready,
        )
        if not model_ready:
            st.caption("Advanced simulation needs the prediction model. Retrain it on the current database schema before running it.")
        if run_adv and model_ready and st.button("Execute Advanced Simulation", key="exec_adv_v508"):
            with st.spinner("Running Bayesian optimization..."):
                best_params = run_bayesian_optimization(model, df, n_trials=120)
            with st.spinner("Running Monte Carlo..."):
                mc_stds = estimate_mc_std_from_data(df)
                sim = MonteCarloSimulator(model, n_simulations=400, **mc_stds).simulate(df, best_params)
            st.success("Advanced simulation completed")
            st.write("Best Params", best_params)
            st.write(
                {
                    "mean_tph": round(sim["mean_throughput"], 3),
                    "min_tph": round(sim["min_throughput"], 3),
                    "max_tph": round(sim["max_throughput"], 3),
                    "std": round(sim["std"], 3),
                }
            )

    with tab_markov:
        st.subheader("Queue-State Transition Model")
        markov = build_markov_transition_model(df)
        state_source = markov["state_source"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Current State", markov["current_state"])
        m2.metric("Most Likely Next State", markov["next_state"])
        m3.metric("Next-State Probability", f"{markov['next_state_prob'] * 100:.1f}%")

        st.markdown("**Cascade Risk Indicator**")
        render_risk_lights(markov["next_state_prob"])

        if markov["critical_state"] is not None:
            m4, m5 = st.columns(2)
            m4.metric("Critical State", markov["critical_state"])
            m5.metric(
                "Critical Transition Probability",
                f"{markov['critical_prob_from_current'] * 100:.1f}%",
            )

        if not markov["transition_probs"].empty:
            st.markdown("**Transition Probability Matrix**")
            transition_probs = markov["transition_probs"]
            transition_counts = markov["transition_counts"]

            sel_idx = 0
            if not transition_probs.empty:
                sel_idx = max(
                    0, transition_probs.index.tolist().index(markov["current_state"])
                ) if markov["current_state"] in transition_probs.index else 0
            selected_state = st.selectbox(
                "Select state to view transitions",
                options=list(transition_probs.index),
                index=sel_idx,
                key="markov_state_selector",
            )

            if selected_state in transition_probs.index:
                row = transition_probs.loc[selected_state]
                fig_bar = px.bar(
                    x=row.index, y=row.values,
                    labels={"x": "Next State", "y": "Probability"},
                    title=f"Transition probabilities from '{selected_state}'",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            st.dataframe(transition_probs, use_container_width=True)
            with st.expander("Transition Counts (raw)", expanded=False):
                st.dataframe(transition_counts, use_container_width=True)

        if "markov_dollar_impact_shift" in df.columns:
            st.markdown("**Dollar Impact per Shift by Shovel**")
            if "shovel_id" in df.columns:
                shovel_ids = sorted(pd.to_numeric(df["shovel_id"], errors="coerce").dropna().astype(int).unique().tolist())
                shovel_ids = [s for s in shovel_ids if s >= 0]
                dollar_data = []
                for sid in shovel_ids:
                    s_df = df[df["shovel_id"] == sid]
                    dollar = float(pd.to_numeric(s_df["markov_dollar_impact_shift"], errors="coerce").mean())
                    if not pd.isna(dollar):
                        dollar_data.append({"shovel_id": sid, "dollar_impact_per_shift": dollar})
                if dollar_data:
                    dollar_df = pd.DataFrame(dollar_data)
                    fig_dollar = px.bar(
                        dollar_df, x="shovel_id", y="dollar_impact_per_shift",
                        labels={"shovel_id": "Shovel", "dollar_impact_per_shift": "USD per Shift"},
                        title="Estimated Dollar Impact per 8-Hour Shift",
                    )
                    st.plotly_chart(fig_dollar, use_container_width=True)
                    st.dataframe(dollar_df, use_container_width=True, hide_index=True)

    with tab_safety:
        st.subheader("Safety Gateline + Execution Export")
        if {"payload", "speed"}.issubset(df.columns):
            vis_df = df.copy()
            
            def tkph_row(row):
                payload = pd.to_numeric(row.get("payload", 0.0), errors="coerce") or 0.0
                speed = pd.to_numeric(row.get("speed", 0.0), errors="coerce") or 0.0
                cycle_distance = pd.to_numeric(row.get("cycle_distance", 3.5), errors="coerce") or 3.5
                r = calculate_tkph(
                    payload=payload,
                    cycle_speed=speed,
                    cycle_distance=cycle_distance,
                    ambient_temp=48.0
                )
                return pd.Series({
                    "calc_tkph": r["real_tkph"],
                    "hourly_speed_exceeded": r["hourly_speed_exceeded"],
                    "max_hourly_speed": r["max_hourly_speed"]
                })

            tkph_data = vis_df.apply(tkph_row, axis=1)
            vis_df["calc_tkph"] = tkph_data["calc_tkph"]
            vis_df["hourly_speed_exceeded"] = tkph_data["hourly_speed_exceeded"]
            vis_df["max_hourly_speed"] = tkph_data["max_hourly_speed"]

            # Determine the dominant speed threshold for the vertical line
            dominant_threshold = int(vis_df["max_hourly_speed"].mode().iloc[0]) if not vis_df["max_hourly_speed"].mode().empty else 28

            fig = px.scatter(
                vis_df, x="speed", y="calc_tkph",
                color=vis_df["hourly_speed_exceeded"].map({True: "Exceeded", False: "Within Limit"}),
                color_discrete_map={"Exceeded": "red", "Within Limit": "blue"},
                title="TKPH Thermal Profile",
                labels={"color": "Hourly Speed Limit", "speed": "Speed (km/h)", "calc_tkph": "Real Site TKPH"}
            )
            fig.add_hline(y=624, line_dash="dash", line_color="red", annotation_text="Tire TKPH Rating (624)")
            fig.add_vline(x=dominant_threshold, line_dash="dot", line_color="orange",
                          annotation_text=f"Max Hourly Speed ({dominant_threshold} km/h)")
            st.plotly_chart(fig, use_container_width=True)

            # Show safety warnings count
            exceeded_count = vis_df["hourly_speed_exceeded"].sum()
            safe_count = len(vis_df) - exceeded_count
            st.caption(f"Hourly speed check: {exceeded_count} points exceed tire max dist/hour, {safe_count} within limit")
        else:
            st.warning("payload/speed columns missing; cannot render TKPH chart")

        summary = build_summary(snap, ledger)

        output_dir = Path(output_dir_input) if output_dir_input else Path.cwd()
        if st.button("Save Dashboard Exports"):
            write_exports(output_dir, ledger, action_df, summary)
            st.success(f"Exports saved to: {output_dir}")

        st.download_button(
            "Download Loss Ledger CSV",
            data=ledger.to_csv(index=False).encode("utf-8"),
            file_name="kinetic_forensic_ledger_v8.0.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Action Plan CSV",
            data=action_df.to_csv(index=False).encode("utf-8"),
            file_name="kinetic_forensic_action_plan_v8.0.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Summary JSON",
            data=json.dumps(summary, indent=2),
            file_name="kinetic_forensic_summary_v8.0.json",
            mime="application/json",
        )

        # v8.08: the bundle is written automatically on Load/Refresh (see the load
        # handler). Here we only show where it went and offer a ZIP download.
        if st.session_state.get("_reports_error"):
            st.error(f"Report auto-save failed: {st.session_state['_reports_error']}")
        elif st.session_state.get("_reports_written"):
            _wdir = st.session_state.get("_reports_dir", str(output_dir))
            _files = st.session_state["_reports_written"]
            st.caption(f"Saved on last Load/Refresh: {_wdir}  ({len(_files)} files)")
            with st.expander("Saved report files", expanded=False):
                for _fname in _files:
                    st.write(f"• {_fname}")
            _zip_bytes_main = build_reports_zip(_wdir, _files)
            if _zip_bytes_main is not None:
                st.download_button(
                    "Download all reports (ZIP)",
                    data=_zip_bytes_main,
                    file_name="fdr_reports.zip",
                    mime="application/zip",
                    key="main_reports_zip",
                )

    st.sidebar.markdown("---")
    st.sidebar.caption("v8.02: TKPH calculation updated to Michelin Real Site formula (Qm × Vm × K1 × K2).")


if __name__ == "__main__":
    main()
