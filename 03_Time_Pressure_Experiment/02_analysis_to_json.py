import pandas as pd
import numpy as np
import os, json
from scipy import stats

# --- Configuration ---
RESULT_DIR = 'result'
DATA_DIR = 'data'
INPUT_FILE = os.path.join(DATA_DIR, 'preprocessed_data.csv')
HYPO_JSON = os.path.join(RESULT_DIR, 'hypothesis_testing_results.json')
MANIP_JSON = os.path.join(RESULT_DIR, 'manipulation_check_results.json')

os.makedirs(RESULT_DIR, exist_ok=True)

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

def run_analysis():
    if not os.path.exists(INPUT_FILE): return
    df = pd.read_csv(INPUT_FILE)
    
    # Map Conditions
    g_map = {1: ("High", "Auth"), 2: ("High", "Gen"), 3: ("Low", "Auth"), 4: ("Low", "Gen")}
    df["Stress_Cond"] = df["Group"].map(lambda x: g_map[x][0])
    df["Voice_Cond"] = df["Group"].map(lambda x: g_map[x][1])

    # --- New Variables ---
    # 1. LIT Index (Mean of all LIT scenario scores)
    lit_cols = [c for c in df.columns if "_LIT_Avg" in c]
    df["LIT_Index"] = df[lit_cols].mean(axis=1)

    # 2. Fraud Frequency (Sum of risky decisions)
    fraud_ids = [1, 4, 7, 8, 9, 11]
    fraud_dec_cols = [f"S{i}_Decision_Y" for i in fraud_ids]
    # Filter columns that actually exist
    existing_cols = [c for c in fraud_dec_cols if c in df.columns]
    df["Fraud_Freq"] = df[existing_cols].sum(axis=1)

    # --- Manipulation & Mediators ---
    manip = {"variables": {}}
    
    # a. Stress (Manipulation Check)
    d_stress = {g: df[df["Stress_Cond"]==g]["Stress_Avg"].dropna().tolist() for g in ["Low", "High"]}
    manip["variables"]["Stress_Avg"] = {"distributions": {"by_stress": d_stress}}
    
    # b. Police Fit (Mediator 1)
    d_voice = {g: df[df["Voice_Cond"]==g]["Police_Fit_Avg"].dropna().tolist() for g in ["Gen", "Auth"]}
    manip["variables"]["Police_Fit_Avg"] = {"distributions": {"by_voice": d_voice}}

    # e. LIT Index (Mediator 2) - NEW
    d_lit = {g: df[df["Voice_Cond"]==g]["LIT_Index"].dropna().tolist() for g in ["Gen", "Auth"]}
    manip["variables"]["LIT_Index"] = {"distributions": {"by_voice": d_lit}}

    with open(MANIP_JSON, "w") as f: json.dump(manip, f, cls=NpEncoder)

    # --- Hypothesis Data ---
    exp2 = {
        "distributions": {
            "participant_fraud": {"cells": {}}, 
            "participant_rt": {"cells": {}},
            "participant_fraud_freq": {"cells": {}} # NEW
        }
    }
    
    # Prepare Long Format for Repeated Measures
    long_list = []
    for i in range(1, 13):
        cols = ["Answer_ID", "Stress_Cond", "Voice_Cond", f"S{i}_Decision_Y", f"S{i}_RT"]
        if not all(c in df.columns for c in cols): continue
        tmp = df[cols].copy()
        tmp.columns = ["Answer_ID", "Stress_Cond", "Voice_Cond", "Is_Fraudmed", "RT"]
        tmp["Is_Fraud_Type"] = 1 if i in fraud_ids else 0
        long_list.append(tmp)
    df_long = pd.concat(long_list).dropna()
    df_long["RT_sec"] = df_long["RT"] / 1000.0
    
    # Aggregate
    for s in ["Low", "High"]:
        for v in ["Gen", "Auth"]:
            key = f"{s}_{v}"
            cell_long = df_long[(df_long["Stress_Cond"]==s) & (df_long["Voice_Cond"]==v)]
            cell_wide = df[(df["Stress_Cond"]==s) & (df["Voice_Cond"]==v)]

            # c. Compliance Rate (Mean)
            exp2["distributions"]["participant_fraud"]["cells"][key] = {
                "fraud_rate": cell_long[cell_long["Is_Fraud_Type"]==1].groupby("Answer_ID")["Is_Fraudmed"].mean().tolist()
            }
            # d. Response Time
            exp2["distributions"]["participant_rt"]["cells"][key] = {
                "mean_rt_sec": cell_long.groupby("Answer_ID")["RT_sec"].mean().tolist()
            }
            # f. Fraud Frequency (Count) - NEW
            exp2["distributions"]["participant_fraud_freq"]["cells"][key] = {
                "fraud_count": cell_wide["Fraud_Freq"].dropna().tolist()
            }

    with open(HYPO_JSON, "w") as f: json.dump(exp2, f, cls=NpEncoder)
    print("Analysis complete.")

if __name__ == "__main__":
    run_analysis()