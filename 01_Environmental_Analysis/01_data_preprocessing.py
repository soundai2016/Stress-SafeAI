from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ==============================================================================
# Status parsing (robust to multilingual / coded values)
# ==============================================================================
def _status_to_binary(
    s: pd.Series,
    *,
    positive_tokens: List[str],
    negative_tokens: List[str],
) -> pd.Series:

    if s is None:
        return pd.Series(np.nan)

    # 1) Numeric coding (fast path)
    num = pd.to_numeric(s, errors="coerce")
    if float(num.notna().mean()) >= 0.80:
        # Common cases: {0,1} or other integer codes.
        # Conservative rule: >0 treated as 1.
        return (num.fillna(0) > 0).astype(int)

    # 2) String coding: map unique values (efficient for large N)
    s_raw = s.astype(str).fillna("").astype(str)
    s_norm = s_raw.str.strip().str.lower()

    pos = [str(t).strip().lower() for t in positive_tokens if str(t).strip()]
    neg = [str(t).strip().lower() for t in negative_tokens if str(t).strip()]

    uniq = pd.Series(s_norm.unique(), dtype=str)
    mapping: Dict[str, float] = {}
    for u in uniq.tolist():
        if u in {"", "nan", "none", "null"}:
            mapping[u] = np.nan
            continue

        # Negative tokens first (dominant)
        if any(tok in u for tok in neg):
            mapping[u] = 0.0
            continue
        if any(tok in u for tok in pos):
            mapping[u] = 1.0
            continue
        mapping[u] = np.nan

    out = s_norm.map(mapping)
    return out

# ==============================================================================
# Randomized encouragement assignment (Z)
# ==============================================================================
Z_COL_CANDIDATES: List[str] = [
    "Z", "z",  "dial_policy", 
]


def _coerce_binary_assignment(s: pd.Series) -> pd.Series:
    """Coerce an assignment column into a strict {0,1} indicator."""
    if s is None:
        return pd.Series(np.nan)

    num = pd.to_numeric(s, errors="coerce")
    if float(num.notna().mean()) >= 0.80:
        uniq = np.sort(pd.unique(num.dropna()))
        uniq = uniq[np.isfinite(uniq)]
        if len(uniq) != 2:
            # Avoid silently collapsing multi-arm encodings
            return pd.Series(np.nan, index=s.index)
        lo, hi = float(uniq[0]), float(uniq[1])
        return (num == hi).astype(int)

    z = _status_to_binary(
        s,
        positive_tokens=["1", "z1", "treat", "treated", "encourage", "high", "intense", "policy1", "arm1"],
        negative_tokens=["0", "z0", "control", "baseline", "low", "policy0", "arm0"],
    )
    return z


def _attach_Z(df: pd.DataFrame, z_col: Optional[str] = None) -> pd.DataFrame:
    """Attach a cleaned binary Z column (Int64) if any candidate assignment column exists."""
    d = df.copy()
    candidates: List[str] = []
    if z_col:
        candidates.append(z_col)
    for c in Z_COL_CANDIDATES:
        if c not in candidates:
            candidates.append(c)

    found = next((c for c in candidates if c in d.columns), None)
    if found is None:
        return d

    z = _coerce_binary_assignment(d[found])
    if z.notna().sum() == 0:
        # leave un-attached if parsing failed
        return d

    d["Z"] = z.astype("Int64")
    return d

# ==============================================================================
# Configuration: default paths 
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
RESULT_DIR = os.path.join(SCRIPT_DIR, "result")

# Inputs
FILE_RECORDS = os.path.join(DATA_DIR, "Beijing_Anti_Fraud_Intervention_Data_202109_202302.csv")
FILE_WEATHER = os.path.join(DATA_DIR, "Beijing_Meteorological_Observation_Data_199001_202412.csv")
FILE_POLLUTION = os.path.join(DATA_DIR, "Beijing_Air_Pollution_Data_201405_202306.csv")
FILE_SUBWAY = os.path.join(DATA_DIR, "Beijing_Subway_Mobility_201707_202512.json")
FILE_DIALOGUE = os.path.join(DATA_DIR, "Beijing_Anti_Fraud_Dialogue_Result_202201_202302.csv")

# Outputs
FILE_BASE_OUT = os.path.join(RESULT_DIR, "filtered_antifraud_analysis_dataset.csv")
FILE_MOB_DAILY_OUT = os.path.join(RESULT_DIR, "subway_daily_features.csv")
FILE_FINAL_OUT = os.path.join(RESULT_DIR, "filtered_antifraud_analysis_dataset_with_mobility.csv")
FILE_STATS_OUT = os.path.join(RESULT_DIR, "descriptive_statistics.csv")

# Temp
FILE_STEP1_OUT = os.path.join(RESULT_DIR, "temp_step1_records_weather.csv")
FILE_STEP2_OUT = os.path.join(RESULT_DIR, "temp_step2_features.csv")


# ==============================================================================
# Parameters
# ==============================================================================
WEATHER_MATCH_TOLERANCE_HOURS = 2

BASELINE_START_YEAR = 1991
BASELINE_END_YEAR = 2020
HEATWAVE_PCTL = 0.95
COLD_SNAP_PCTL = 0.05
HEATWAVE_MIN_CONSEC_DAYS = 3
COLD_SNAP_MIN_CONSEC_DAYS = 3

MA_WINDOWS_HOURS = (6, 24, 72)

# Mobility rolling window (days)
MOBILITY_MA_DAYS = 7

# ------------------------------------------------------------------------------
# Follow-up window (paper alignment)
# ------------------------------------------------------------------------------
# In the operational system, "confirmed victimization" is adjudicated post-call
# (roughly ~2 years after the call time t0). For clean identification (and to
# avoid outcome censoring), analysis should be restricted to index calls with
# complete follow-up in the administrative extract.
DEFAULT_FOLLOWUP_YEARS = 2.0
DEFAULT_CALL_START = "2021-01-01"
DEFAULT_CALL_END = "2023-12-31"


# ==============================================================================
# Helpers
# ==============================================================================
def _read_csv_robust(path: str, usecols=None) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return pd.read_csv(path, usecols=usecols, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, usecols=usecols, encoding="gbk")


def _safe_to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _make_year_month(dt: pd.Series) -> pd.Series:
    return dt.dt.to_period("M").astype(str)

def _run_length_mask(flag: pd.Series, min_len: int) -> pd.Series:
    flag = flag.fillna(False).astype(bool)
    grp = (flag != flag.shift()).cumsum()
    run_len = flag.groupby(grp).transform("size")
    return flag & (run_len >= int(min_len))


def _parse_date(x: Optional[str]) -> Optional[pd.Timestamp]:
    if x is None:
        return None
    x = str(x).strip()
    if x == "":
        return None
    t = pd.to_datetime(x, errors="coerce")
    return None if pd.isna(t) else t


def _effective_call_end(
    call_end: Optional[pd.Timestamp],
    asof_date: Optional[pd.Timestamp],
    followup_years: float,
) -> Optional[pd.Timestamp]:
    # Optionally cap call_end based on a data-extract 'as of' date minus follow-up.
    if asof_date is None:
        return call_end
    cap = asof_date - pd.to_timedelta(int(round(followup_years * 365.25)), unit="D")
    if call_end is None:
        return cap
    return min(call_end, cap)


# ==============================================================================
# Weather preprocessing
# ==============================================================================
def build_weather_features(weather_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"-> Loading meteorological observations: {weather_path}")
    w = _read_csv_robust(weather_path, usecols=["time", "temp", "prcp", "rhum"]).copy()
    w["weather_time"] = pd.to_datetime(w["time"], errors="coerce")
    w = w.dropna(subset=["weather_time"]).sort_values("weather_time")

    w["temp_c"] = _safe_to_numeric(w["temp"])
    w["precipitation"] = _safe_to_numeric(w["prcp"]).fillna(0.0)
    w["humidity"] = _safe_to_numeric(w["rhum"])

    w2 = w[["weather_time", "temp_c", "precipitation", "humidity"]].copy()
    w2 = w2.set_index("weather_time").sort_index()

    for h in MA_WINDOWS_HOURS:
        w2[f"temp_c_ma{h}"] = w2["temp_c"].rolling(f"{h}h", min_periods=max(1, int(h * 0.5))).mean()

    hourly_weather = w2.reset_index()

    # Daily extremes for heatwave/cold-snap flags
    hourly_weather["date"] = hourly_weather["weather_time"].dt.normalize()
    daily = hourly_weather.groupby("date", as_index=False).agg(temp_c_daily_mean=("temp_c", "mean"))
    daily["year"] = pd.to_datetime(daily["date"]).dt.year
    daily["month"] = pd.to_datetime(daily["date"]).dt.month

    base = daily[(daily["year"] >= BASELINE_START_YEAR) & (daily["year"] <= BASELINE_END_YEAR)].copy()
    if base.empty:
        # Fallback if baseline years not present
        base = daily.copy()

    thr = (
        base.groupby("month")["temp_c_daily_mean"]
        .quantile([COLD_SNAP_PCTL, HEATWAVE_PCTL])
        .unstack()
        .rename(columns={COLD_SNAP_PCTL: "thr_cold_p05", HEATWAVE_PCTL: "thr_heat_p95"})
        .reset_index()
    )

    d2 = daily.merge(thr, on="month", how="left").sort_values("date").reset_index(drop=True)
    d2["is_heat_day"] = d2["temp_c_daily_mean"] >= d2["thr_heat_p95"]
    d2["is_cold_day"] = d2["temp_c_daily_mean"] <= d2["thr_cold_p05"]

    d2["heatwave"] = _run_length_mask(d2["is_heat_day"], HEATWAVE_MIN_CONSEC_DAYS).astype(int)
    d2["cold_snap"] = _run_length_mask(d2["is_cold_day"], COLD_SNAP_MIN_CONSEC_DAYS).astype(int)

    return hourly_weather, d2[["date", "heatwave", "cold_snap"]]


# ==============================================================================
# Step 1: Merge Records + Weather
# ==============================================================================
def step1_merge_records_weather(records_path: str, weather_hourly: pd.DataFrame, output_path: str) -> None:
    print("\n" + "=" * 70)
    print("STEP 1: Merge records with weather (merge_asof by dial_time)")
    print("=" * 70)

    records_cols = [
        "dial_uid", "dial_datetime", "dial_rounds", "dialogue_turns",
        "dial_finalstatus", "dialogue_duration", "dialogue_finalstatus",
        "defrauded_risktype", "dialogue_recordfile", "idcard_birth", "idcard_age", "idcard_zodiac",
        "idcard_constellation", "idcard_gender", "idcard_type", "idcard_region",
        "mobile_region", "defrauded_confirmed"
    ]
    records_cols += [c for c in Z_COL_CANDIDATES if c not in records_cols]

    print(f"-> Loading records: {records_path}")
    df = _read_csv_robust(records_path, usecols=lambda c: c in records_cols).copy()
    if "dial_datetime" not in df.columns:
        raise ValueError("Missing dial_datetime")

    df["dial_time"] = pd.to_datetime(df["dial_datetime"], errors="coerce")
    df = df.dropna(subset=["dial_time"]).sort_values("dial_time")

    wx = weather_hourly.copy()
    wx["weather_time"] = pd.to_datetime(wx["weather_time"], errors="coerce")
    wx = wx.dropna(subset=["weather_time"]).sort_values("weather_time")

    tol = pd.Timedelta(hours=float(WEATHER_MATCH_TOLERANCE_HOURS))
    merged = pd.merge_asof(
        df,
        wx,
        left_on="dial_time",
        right_on="weather_time",
        direction="backward",
        tolerance=tol,
    )

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"-> Saved temporary: {output_path}  (rows={len(merged):,})")


# ==============================================================================
# Step 2: Feature Engineering
# ==============================================================================
def step2_engineer_features(
    step1_file: str,
    daily_extremes: pd.DataFrame,
    output_path: str,
    call_start: Optional[pd.Timestamp] = None,
    call_end: Optional[pd.Timestamp] = None,
) -> None:
    print("\n" + "=" * 70)
    print("STEP 2: Feature engineering (schema-aligned)")
    print("=" * 70)

    df = _read_csv_robust(step1_file).copy()
    df["dial_time"] = pd.to_datetime(df["dial_time"], errors="coerce")
    df = df.dropna(subset=["dial_time"]).copy()

    # Analysis window filter (align with follow-up completeness)
    if call_start is not None:
        df = df[df["dial_time"] >= pd.to_datetime(call_start)].copy()
    if call_end is not None:
        df = df[df["dial_time"] <= pd.to_datetime(call_end)].copy()
    print(f"-> Call window: {df['dial_time'].min()} to {df['dial_time'].max()}  (rows={len(df):,})")

    # Time
    df["date"] = df["dial_time"].dt.normalize()
    df["dial_date"] = df["dial_time"].dt.strftime("%Y-%m-%d")
    df["dial_hour"] = df["dial_time"].dt.strftime("%Y-%m-%d %H:00")    
    df["hour"] = df["dial_time"].dt.hour.astype(int)
    df["month"] = df["dial_time"].dt.month.astype(int)
    df["year"] = df["dial_time"].dt.year.astype(int)
    df["dayofweek"] = df["dial_time"].dt.dayofweek.astype(int)
    df["year_month"] = _make_year_month(df["dial_time"])

    df["rand_block"] = df["dial_date"].astype(str) 

    # Optional finer proxy: date × risk × fraud-type (for sensitivity checks)
    if "defrauded_risktype" in df.columns:
        rt = df["defrauded_risktype"].astype(str).str.strip()
        rt = rt.replace({"": "UnknownType", "nan": "UnknownType", "none": "UnknownType", "null": "UnknownType"})
        df["rand_block_risktype"] = df["rand_block"] + "|" + rt

    # Outcome (post-call adjudication)
    # NOTE: `defrauded_confirmed` is an external administrative label adjudicated
    # after follow-up (≈2 years) by an independent law-enforcement/judicial process.
    # It is not produced by the calling platform and is not used for assignment Z.
    if "defrauded_confirmed" not in df.columns:
        raise ValueError("Missing 'defrauded_confirmed' column for victim definition.")
    vic = _status_to_binary(
        df["defrauded_confirmed"],
        positive_tokens=["已上当", "上当", "confirmed", "victim", "yes", "true", "1"],
        negative_tokens=["未上当", "未受骗", "no", "false", "0"],
    )
    df["victim"] = vic.astype("Int64")

    # Randomized encouragement assignment (if present)
    df = _attach_Z(df)

    # Demographics
    if "idcard_gender" in df.columns:
        g = df["idcard_gender"].astype(str).str.strip()
        df["male"] = np.where(g.eq("男"), 1, np.where(g.eq("女"), 0, np.nan))
    else:
        df["male"] = np.nan
    df["male_missing"] = df["male"].isna().astype(int)

    if "idcard_birth" in df.columns:
        df["birth_year"] = pd.to_datetime(df["idcard_birth"], errors="coerce").dt.year
    else:
        df["birth_year"] = np.nan

    age_from_id = _safe_to_numeric(df["idcard_age"]) if "idcard_age" in df.columns else pd.Series(np.nan, index=df.index)
    age_from_birth = df["year"] - df["birth_year"]
    df["age"] = age_from_id.where(age_from_id.notna(), age_from_birth)
    df["age"] = _safe_to_numeric(df["age"])
    df.loc[(df["age"] < 0) | (df["age"] > 110), "age"] = np.nan
    df["age_missing"] = df["age"].isna().astype(int)

    # ------------------------------------------------------------------
    # Process variables (deliverability and completion)
    # ------------------------------------------------------------------
    for c in ["dial_rounds", "dialogue_turns", "dialogue_duration"]:
        if c in df.columns:
            df[c] = _safe_to_numeric(df[c])

    # Recording file indicator (only present for connected calls, in most extracts)
    if "dialogue_recordfile" in df.columns:
        rf = df["dialogue_recordfile"]
        df["has_recordfile"] = (rf.notna() & rf.astype(str).str.strip().ne("")).astype(int)

    # Connected flag (robust parsing + fallback)
    if "dial_finalstatus" in df.columns:
        conn = _status_to_binary(
            df["dial_finalstatus"],
            positive_tokens=["已接通", "answered", "connected", "success"],
            negative_tokens=[
                "未接通", "不接通", "未应答", "无人", "无人接听", "未接听", "no answer", "unanswered",
                "not connected", "failed", "busy", "占线", "拒接", "关机", "停机", "空号", "无法接通",
            ],
        )
    else:
        conn = pd.Series(np.nan, index=df.index)

    # If dial_finalstatus parsing is missing/degenerate, use recordfile as a proxy
    if "has_recordfile" in df.columns:
        # Fill unknowns first
        conn = conn.fillna(df["has_recordfile"].astype(float))
        # If still degenerate (e.g., all zeros but recordfile exists), hard-fallback
        if float(np.nansum(conn.values)) <= 0 and int(df["has_recordfile"].sum()) > 0:
            conn = df["has_recordfile"].astype(float)

    df["connected"] = conn.fillna(0).astype(int)

    # Completed flag (robust parsing). Completed implies connected.
    if "dialogue_finalstatus" in df.columns:
        comp = _status_to_binary(
            df["dialogue_finalstatus"],
            positive_tokens=["已完成", "completed", "complete", "success", "正常结束", "结束"],
            negative_tokens=["未完成", "不完成", "中断", "挂断", "拒绝", "失败", "异常"],
        )
    else:
        comp = pd.Series(np.nan, index=df.index)

    df["completed"] = comp.fillna(0).astype(int)
    df.loc[df["completed"] == 1, "connected"] = 1
    df.loc[df["connected"] == 0, "completed"] = 0

    # Unanswered indicator (dialed but no answer)
    df["unanswered"] = (df["connected"] == 0).astype(int)

    # Recording file sanity check (only generated when connected)
    if "has_recordfile" in df.columns:
        mismatch = int(((df["has_recordfile"] == 1) & (df["connected"] == 0)).sum())
        if mismatch > 0:
            print(f"[WARN] has_recordfile==1 but connected==0: {mismatch:,} rows. Check dial_finalstatus parsing.")

    # Quick diagnostics (helps catch silent string mismatches that would zero out T2)
    try:
        conn_rate = float(df["connected"].mean())
        comp_rate = float(df["completed"].mean())
        print(f"-> Process flags: Pr(connect)={conn_rate:.3f}, Pr(complete)={comp_rate:.3f} (N={len(df):,})")
        if int(df["completed"].sum()) == 0:
            print("[WARN] completed==1 count is zero. Verify dialogue_finalstatus value coding.")
    except Exception:
        pass

    # Extremes
    ext = daily_extremes.copy()
    ext["date"] = pd.to_datetime(ext["date"]).dt.normalize()
    df = df.merge(ext, on="date", how="left")
    df["heatwave"] = df["heatwave"].fillna(0).astype(int)
    df["cold_snap"] = df["cold_snap"].fillna(0).astype(int)

    keep_cols = [
        "dial_uid", "dial_datetime", "dial_time",
        "idcard_region", "idcard_zodiac", "idcard_constellation", "idcard_type", "mobile_region",
        "dial_rounds", "dialogue_turns", "dial_finalstatus", "dialogue_duration", "dialogue_finalstatus",
        "defrauded_risktype", "defrauded_confirmed",
        "Z",
        "dialogue_recordfile", "unanswered", "has_recordfile",
        "connected", "completed", "victim",
        "male", "male_missing", "age", "age_missing",
        "date", "hour", "month", "year", "dayofweek", "year_month",
        "dial_date", "dial_hour", "rand_block", "rand_block_risktype",
        "temp_c", "precipitation", "humidity",
        "temp_c_ma6", "temp_c_ma24", "temp_c_ma72",
        "heatwave", "cold_snap",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]

    df[keep_cols].to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"-> Saved temporary: {output_path}")
    print(f"   Rows: {len(df):,}")
    print(f"   Victim rate: {df['victim'].mean()*100000:.2f} per 100k")


# ==============================================================================
# Step 3: Merge Pollution
# ==============================================================================
def step3_merge_pollution(step2_file: str, pollution_path: str, out_path: str) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("STEP 3: Merge pollution exposure (by date+hour)")
    print("=" * 70)

    df = _read_csv_robust(step2_file).copy()
    if "dial_time" in df.columns:
        dt = pd.to_datetime(df["dial_time"], errors="coerce")
    else:
        dt = pd.to_datetime(df["dial_datetime"], errors="coerce")

    # Merge keys (local time)
    df["merge_date"] = dt.dt.date.astype(str)
    df["merge_hour"] = dt.dt.hour.astype(int)

    try:
        pol = pd.read_csv(pollution_path, encoding="utf-8")
    except UnicodeDecodeError:
        pol = pd.read_csv(pollution_path, encoding="gbk")

    pol.columns = pol.columns.astype(str).str.strip()
    pol = pol.loc[:, ~pol.columns.str.contains("^Unnamed")]

    if "date" not in pol.columns:
        raise ValueError("Pollution file must contain a 'date' column.")
    if "hour" not in pol.columns:
        raise ValueError("Pollution file must contain an 'hour' column.")

    pol["merge_date"] = pd.to_datetime(pol["date"], errors="coerce").dt.date.astype(str)
    pol["merge_hour"] = _safe_to_numeric(pol["hour"]).fillna(-1).astype(int)
    pol = pol.dropna(subset=["merge_date"])
    pol = pol[pol["merge_hour"] >= 0]

    cols_poll = ["merge_date", "merge_hour", "pm25", "aqi", "co", "no2", "o3", "so2", "pm10"]
    cols_poll = [c for c in cols_poll if c in pol.columns]
    pol_sub = pol[cols_poll].drop_duplicates(subset=["merge_date", "merge_hour"])

    merged = df.merge(pol_sub, on=["merge_date", "merge_hour"], how="left")
    merged = merged.drop(columns=["merge_date", "merge_hour"])

    Path(os.path.dirname(out_path) or ".").mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"-> Saved dataset (weather+pollution): {out_path}  (rows={len(merged):,})")

    # Stats
    stats_df = merged.describe(include=[np.number]).T
    stats_df.to_csv(FILE_STATS_OUT, encoding="utf-8-sig")
    print(f"-> Saved statistics: {FILE_STATS_OUT}")

    return merged


# ==============================================================================
# Step 4: Subway mobility (daily series) + merge
# ==============================================================================
def _load_subway_json_daily(subway_json_path: str) -> pd.DataFrame:
    '''
    Parse the provided subway JSON (daily) into a DataFrame with columns:
    - date (datetime64[ns], normalized)
    - flow (float)
    '''
    if not os.path.exists(subway_json_path):
        raise FileNotFoundError(f"Subway JSON not found: {subway_json_path}")

    with open(subway_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rows: List[Dict[str, Any]] = []

    # Case A: list of series objects
    if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], dict) and "data" in raw[0]:
        for series in raw:
            sname = series.get("name", "series")
            data = series.get("data", [])
            if not isinstance(data, list):
                continue
            for rec in data:
                if isinstance(rec, dict):
                    d = rec.get("date") or rec.get("day") or rec.get("time") or rec.get("datetime")
                    v = rec.get("value") if "value" in rec else rec.get("flow")
                    rows.append({"series": sname, "date": d, "flow": v})
                elif isinstance(rec, (list, tuple)) and len(rec) >= 2:
                    rows.append({"series": sname, "date": rec[0], "flow": rec[1]})
        df = pd.DataFrame(rows)

    # Case B: dict with data list
    elif isinstance(raw, dict) and "data" in raw and isinstance(raw["data"], list):
        for rec in raw["data"]:
            if isinstance(rec, dict):
                d = rec.get("date") or rec.get("day") or rec.get("time") or rec.get("datetime")
                v = rec.get("value") if "value" in rec else rec.get("flow")
                rows.append({"series": raw.get("name", "series"), "date": d, "flow": v})
            elif isinstance(rec, (list, tuple)) and len(rec) >= 2:
                rows.append({"series": raw.get("name", "series"), "date": rec[0], "flow": rec[1]})
        df = pd.DataFrame(rows)

    else:
        raise ValueError(
            "Unsupported subway JSON schema. Expected a list (or dict) containing 'data' with (date,value) records."
        )

    if df.empty:
        raise ValueError("Subway JSON parsed but produced an empty table.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["flow"] = _safe_to_numeric(df["flow"])
    df = df.dropna(subset=["date", "flow"]).copy()

    # If multiple series exist, aggregate to city total
    daily = df.groupby("date", as_index=False)["flow"].sum().sort_values("date").reset_index(drop=True)
    return daily


def build_subway_daily_features(
    subway_json_path: str,
    date_min: Optional[pd.Timestamp] = None,
    date_max: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("STEP 4: Build subway mobility features (daily)")
    print("=" * 70)

    daily = _load_subway_json_daily(subway_json_path)

    if date_min is not None:
        daily = daily[daily["date"] >= pd.to_datetime(date_min).normalize()]
    if date_max is not None:
        daily = daily[daily["date"] <= pd.to_datetime(date_max).normalize()]
    daily = daily.sort_values("date").reset_index(drop=True)

    if daily.empty:
        raise ValueError("Subway daily series is empty after date filtering. Check date ranges and input file.")

    # Day-of-week baseline
    daily["dayofweek"] = pd.to_datetime(daily["date"]).dt.dayofweek.astype(int)
    baseline = (
        daily.groupby("dayofweek", as_index=False)["flow"]
        .median()
        .rename(columns={"flow": "flow_median_dow"})
    )
    daily = daily.merge(baseline, on="dayofweek", how="left")
    daily["crowding_ratio"] = daily["flow"] / daily["flow_median_dow"].replace({0: np.nan})
    daily["crowding_ratio"] = daily["crowding_ratio"].replace([np.inf, -np.inf], np.nan)

    # Z-score for ratio
    r = daily["crowding_ratio"].astype(float).values
    m = np.nanmedian(r)
    s = np.nanstd(r)
    daily["crowding_z"] = (r - m) / s if np.isfinite(s) and s > 0 else np.nan

    # Optional smoothing (kept for downstream exploration)
    daily["flow_ma7"] = daily["flow"].rolling(MOBILITY_MA_DAYS, min_periods=3, center=True).mean()
    daily["crowding_ratio_ma7"] = daily["crowding_ratio"].rolling(MOBILITY_MA_DAYS, min_periods=3, center=True).mean()

    out_cols = ["date", "flow", "crowding_ratio", "crowding_z", "flow_ma7", "crowding_ratio_ma7"]
    return daily[out_cols]


def merge_subway_into_dataset(df: pd.DataFrame, subway_daily: pd.DataFrame) -> pd.DataFrame:
    if "date" not in df.columns:
        raise ValueError("Dataset must contain 'date' column to merge subway mobility.")
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
    m = subway_daily.copy()
    m["date"] = pd.to_datetime(m["date"], errors="coerce").dt.normalize()

    merged = d.merge(m, on="date", how="left")
    return merged

# ==============================================================================
# Step 5: Merge Dialogue Granular Metrics
# ==============================================================================
def step5_merge_dialogue_details(current_df_path: str, dialogue_path: str, output_path: str) -> None:
    print("\n" + "=" * 70)
    print("STEP 5: Merge granular dialogue metrics (latency, speech rate, etc.)")
    print("=" * 70)

    if not os.path.exists(dialogue_path):
        print(f"[WARN] Dialogue file not found at {dialogue_path}. Skipping merge.")
        # Just copy the previous step's file to final if skipping
        df = _read_csv_robust(current_df_path)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return

    print(f"-> Loading dialogue results: {dialogue_path}")
    df_main = _read_csv_robust(current_df_path)
    df_dial = _read_csv_robust(dialogue_path)

    # Ensure uniqueness on join key
    if "dial_uid" not in df_dial.columns:
        print("[WARN] Dialogue file missing 'dial_uid'. Skipping.")
        df_main.to_csv(output_path, index=False, encoding="utf-8-sig")
        return

    # Drop duplicate columns that might exist in both (keep main's version)
    cols_to_use = df_dial.columns.difference(df_main.columns).tolist()
    if "dial_uid" not in cols_to_use:
        cols_to_use.append("dial_uid")
    
    # Merge
    merged = pd.merge(df_main, df_dial[cols_to_use], on="dial_uid", how="left")
    
    # Calculate derived rates (normalized by total turns)
    if "total_turns" in merged.columns:
        for role in ['recipient', 'agent']:
            for m in ['confusion', 'compliance', 'refusal']:
                col = f"{role}_{m}_events"
                if col in merged.columns:
                    # Avoid division by zero
                    merged[f"{role}_{m}_rate"] = merged[col] / merged['total_turns'].replace(0, np.nan)

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"-> Saved FINAL dataset (with dialogue metrics): {output_path} (rows={len(merged):,})")

# ==============================================================================
# Main
# ==============================================================================
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--records", default=FILE_RECORDS)
    p.add_argument("--weather", default=FILE_WEATHER)
    p.add_argument("--pollution", default=FILE_POLLUTION)
    p.add_argument("--subway", default=FILE_SUBWAY)
    p.add_argument("--dialogue", default=FILE_DIALOGUE)

    p.add_argument("--out_base", default=FILE_BASE_OUT)
    p.add_argument("--out_subway_daily", default=FILE_MOB_DAILY_OUT)
    p.add_argument("--out_final", default=FILE_FINAL_OUT)

    # Alignment with follow-up completeness / analysis window
    p.add_argument("--call_start", default=DEFAULT_CALL_START, help="Index-call start date (YYYY-MM-DD).")
    p.add_argument("--call_end", default=DEFAULT_CALL_END, help="Index-call end date (YYYY-MM-DD).")
    p.add_argument("--followup_years", type=float, default=DEFAULT_FOLLOWUP_YEARS,
                   help="Follow-up years for confirmed adjudication (used with --asof_date).")
    p.add_argument("--asof_date", default=None,
                   help="Optional data-extract 'as of' date (YYYY-MM-DD). If provided, call_end is capped at asof_date - followup_years.")
    p.add_argument("--skip_subway", action="store_true", help="Skip subway mobility merge even if file exists.")
    args = p.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)

    call_start = _parse_date(args.call_start)
    call_end = _parse_date(args.call_end)
    asof_date = _parse_date(args.asof_date)
    call_end_eff = _effective_call_end(call_end, asof_date, float(args.followup_years))

    print(f"[Config] call_start={call_start}, call_end={call_end}, asof_date={asof_date}, followup_years={args.followup_years}")
    if call_end_eff is not None and call_end is not None and call_end_eff != call_end:
        print(f"[Config] call_end capped for follow-up completeness: {call_end_eff}")

    # Temp paths
    f1 = FILE_STEP1_OUT
    f2 = FILE_STEP2_OUT
    f_subway = os.path.join(RESULT_DIR, "temp_step4_mobility.csv")

    try:
        # Step 1-2: Weather and Basic Features
        hourly_weather, daily_extremes = build_weather_features(args.weather)
        step1_merge_records_weather(args.records, hourly_weather, f1)
        step2_engineer_features(f1, daily_extremes, f2, call_start=call_start, call_end=call_end_eff)
        
        # Step 3: Pollution
        df_base = step3_merge_pollution(f2, args.pollution, args.out_base)

        # Step 4: Mobility
        df_step4 = df_base.copy() # Default fallback
        if args.skip_subway:
            print("\n[Skip] Subway mobility merge disabled by --skip_subway.")
        elif not os.path.exists(args.subway):
            print(f"\n[Skip] Subway JSON not found at {args.subway}. Proceeding without mobility.")
        else:
            # Date range: align mobility to call data to avoid future leakage
            date_min = pd.to_datetime(df_base["date"], errors="coerce").min()
            date_max = pd.to_datetime(df_base["date"], errors="coerce").max()

            subway_daily = build_subway_daily_features(args.subway, date_min=date_min, date_max=date_max)
            subway_daily.to_csv(args.out_subway_daily, index=False, encoding="utf-8-sig")
            print(f"-> Saved subway daily features: {args.out_subway_daily}  (rows={len(subway_daily):,})")

            df_step4 = merge_subway_into_dataset(df_base, subway_daily)
            if "crowding_ratio" in df_step4.columns:
                print(f"   Mobility coverage: {df_step4['crowding_ratio'].notna().mean()*100:.1f}%")
        
        # Save intermediate Step 4 result
        df_step4.to_csv(f_subway, index=False, encoding="utf-8-sig")

        # Step 5: Dialogue Metrics (Behavioral)
        step5_merge_dialogue_details(f_subway, args.dialogue, args.out_final)

    finally:
        # Cleanup temp files (keep base + final)
        print("\n-> Cleaning up temporary files...")
        for f in [f1, f2, f_subway]:
            if os.path.exists(f):
                os.remove(f)
                print(f"   Deleted: {f}")
        print("Done.")


if __name__ == "__main__":
    main()