import pandas as pd
import numpy as np
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import json
import os
import sys

# --- CONFIGURATION ---
INPUT_FILE_1 = "data/survey1_vocal_cues.xlsx"
INPUT_FILE_2 = "data/survey2_linguistic_cues.xlsx"
OUTPUT_JSON = "result/experiment_results.json" 

class NpEncoder(json.JSONEncoder):
    """Handle Numpy types for JSON serialization"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)

def load_data(file_path):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return None
    return pd.read_excel(file_path)

def get_ttest_stats(group1_data, group2_data):
    """Calculate mean, se, t-stat, p-value AND return raw data for violins"""
    # Drop NaNs to ensure clean plotting data
    g1 = group1_data.dropna()
    g2 = group2_data.dropna()
    
    t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)
    
    return {
        "mean_1": g1.mean(),
        "se_1": g1.std() / np.sqrt(len(g1)),
        "n_1": len(g1),
        "data_1": g1.tolist(),  
        
        "mean_2": g2.mean(),
        "se_2": g2.std() / np.sqrt(len(g2)),
        "n_2": len(g2),
        "data_2": g2.tolist(),  
        
        "t_stat": t_stat,
        "p_val": p_val
    }

def process_experiment_1():
    """Process Vocal Cues (Dialect & Tone)"""
    df = load_data(INPUT_FILE_1)
    if df is None: return None

    # Prep Variables
    df['Dialect'] = np.where(df['Random_Group'].str.contains('PT'), 0, 1) 
    df['Tone'] = np.where(df['Random_Group'].str.contains('friendly'), 0, 1) 
    df['Police_Schema_Fit'] = (df['fit_dialect_used'] + df['fit_tone_used']) / 2

    # --- Analysis A: Main Effect of Dialect ---
    pt_fit = df[df['Dialect'] == 0]['Police_Schema_Fit']
    hn_fit = df[df['Dialect'] == 1]['Police_Schema_Fit']
    res_a = get_ttest_stats(pt_fit, hn_fit)
    res_a.update({'label_1': 'Mandarin\n(PT)', 'label_2': 'Henan\n(HN)'})

    # --- Analysis B: Main Effect of Tone ---
    fr_fit = df[df['Tone'] == 0]['Police_Schema_Fit']
    un_fit = df[df['Tone'] == 1]['Police_Schema_Fit']
    res_b = get_ttest_stats(fr_fit, un_fit)
    res_b.update({'label_1': 'Friendly', 'label_2': 'Unfriendly'})

    # --- Analysis C: Interaction (Updated for Violin) ---
    # We need RAW DATA for 4 subgroups for the interaction violin plot
    
    # Dialect 0 (PT)
    data_pt_fr = df[(df['Dialect']==0) & (df['Tone']==0)]['Police_Schema_Fit'].dropna()
    data_pt_un = df[(df['Dialect']==0) & (df['Tone']==1)]['Police_Schema_Fit'].dropna()
    # Dialect 1 (HN)
    data_hn_fr = df[(df['Dialect']==1) & (df['Tone']==0)]['Police_Schema_Fit'].dropna()
    data_hn_un = df[(df['Dialect']==1) & (df['Tone']==1)]['Police_Schema_Fit'].dropna()

    # ANOVA P-values (No change here)
    model = smf.ols('Police_Schema_Fit ~ C(Dialect) + C(Tone) + C(Dialect):C(Tone)', data=df).fit()
    anova = sm.stats.anova_lm(model, typ=2)
    
    res_c = {
        'means': {
            'pt_friendly': data_pt_fr.mean(),
            'pt_unfriendly': data_pt_un.mean(),
            'hn_friendly': data_hn_fr.mean(),
            'hn_unfriendly': data_hn_un.mean()
        },
        'raw_data': { # [新增]
            'pt_friendly': data_pt_fr.tolist(),
            'pt_unfriendly': data_pt_un.tolist(),
            'hn_friendly': data_hn_fr.tolist(),
            'hn_unfriendly': data_hn_un.tolist()
        },
        'p_values': {
            'dialect': anova.loc['C(Dialect)', 'PR(>F)'],
            'tone': anova.loc['C(Tone)', 'PR(>F)'],
            'interaction': anova.loc['C(Dialect):C(Tone)', 'PR(>F)']
        }
    }

    return {'panel_a': res_a, 'panel_b': res_b, 'panel_c': res_c}

def process_experiment_2():
    """Process Linguistic Cues"""
    df = load_data(INPUT_FILE_2)
    if df is None: return None

    # --- Prep Concreteness Data ---
    df_conc = df[df['Random_Group'].isin(['random1', 'random2'])].copy()
    df_conc['high_concrete'] = df_conc['Random_Group'].apply(lambda x: 1 if x == 'random1' else 0)
    
    # Panel A
    res_a = get_ttest_stats(
        df_conc[df_conc['high_concrete']==1]['police_fit'], 
        df_conc[df_conc['high_concrete']==0]['police_fit']
    )
    res_a.update({'label_1': 'High\nConcrete', 'label_2': 'Low\nConcrete'})

    # Panel B
    res_b = get_ttest_stats(
        df_conc[df_conc['high_concrete']==1]['willingness_answer'],
        df_conc[df_conc['high_concrete']==0]['willingness_answer']
    )
    res_b.update({'label_1': 'High\nConcrete', 'label_2': 'Low\nConcrete'})

    # --- Prep Assertiveness Data ---
    df_assert = df[df['Random_Group'].isin(['random3', 'random4'])].copy()
    df_assert['is_assertive'] = df_assert['Random_Group'].apply(lambda x: 1 if x == 'random4' else 0)

    # Panel C
    res_c = get_ttest_stats(
        df_assert[df_assert['is_assertive']==0]['police_fit'],
        df_assert[df_assert['is_assertive']==1]['police_fit']
    )
    res_c.update({'label_1': 'Non-Assertive', 'label_2': 'Assertive'})

    # Panel D
    res_d = get_ttest_stats(
        df_assert[df_assert['is_assertive']==0]['willingness_answer'],
        df_assert[df_assert['is_assertive']==1]['willingness_answer']
    )
    res_d.update({'label_1': 'Non-Assertive', 'label_2': 'Assertive'})

    return {'panel_a': res_a, 'panel_b': res_b, 'panel_c': res_c, 'panel_d': res_d}

if __name__ == '__main__':
    data_exp1 = process_experiment_1()
    data_exp2 = process_experiment_2()

    final_data = {
        "experiment_a": data_exp1,
        "experiment_b": data_exp2
    }

    if not os.path.exists('result'):
        os.makedirs('result')

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, cls=NpEncoder, indent=4)
        print(f"Violin-ready data processed and saved to {OUTPUT_JSON}")