import pandas as pd
import numpy as np
import os
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# --- Configuration ---
DATA_DIR = 'data'
# Auto-detect input file (CSV or Excel)
if os.path.exists(os.path.join(DATA_DIR, 'suvey_stress_data.xlsx')):
    INPUT_FILE = os.path.join(DATA_DIR, 'suvey_stress_data.xlsx')
    IS_EXCEL = True
else:
    # Fallback to the uploaded CSV name or standard name
    INPUT_FILE = os.path.join(DATA_DIR, 'raw_survey_data.csv') 
    IS_EXCEL = False

OUTPUT_FILE = os.path.join(DATA_DIR, 'preprocessed_data.csv')
os.makedirs(DATA_DIR, exist_ok=True)

# Question Mappings
SCENARIO_Q_IDS = {
    "S1": {"HA": "Q2.4", "HL": "Q3.4", "LA": "Q4.4", "LL": "Q5.4"},
    "S2": {"HA": "Q2.11", "HL": "Q3.8", "LA": "Q4.8", "LL": "Q5.8"},
    "S3": {"HA": "Q2.15", "HL": "Q3.15", "LA": "Q4.12", "LL": "Q5.12"},
    "S4": {"HA": "Q2.19", "HL": "Q3.19", "LA": "Q4.16", "LL": "Q5.16"},
    "S5": {"HA": "Q2.26", "HL": "Q3.23", "LA": "Q4.20", "LL": "Q5.23"},
    "S6": {"HA": "Q2.30", "HL": "Q3.27", "LA": "Q4.24", "LL": "Q5.30"},
    "S7": {"HA": "Q2.34", "HL": "Q3.34", "LA": "Q4.31", "LL": "Q5.34"},
    "S8": {"HA": "Q2.38", "HL": "Q3.38", "LA": "Q4.35", "LL": "Q5.38"},
    "S9": {"HA": "Q2.45", "HL": "Q3.42", "LA": "Q4.39", "LL": "Q5.42"},
    "S10": {"HA": "Q2.49", "HL": "Q3.46", "LA": "Q4.46", "LL": "Q5.46"},
    "S11": {"HA": "Q2.53", "HL": "Q3.50", "LA": "Q4.50", "LL": "Q5.50"},
    "S12": {"HA": "Q2.57", "HL": "Q3.54", "LA": "Q4.54", "LL": "Q5.57"}
}

LIT_Q_IDS = {
    "S1": {"HA": ["Q2.6", "Q2.7", "Q2.8"]},
    "S3": {"HL": ["Q3.10", "Q3.11", "Q3.12"]},
    "S4": {"HA": ["Q2.21", "Q2.22", "Q2.23"], "LL": ["Q5.18", "Q5.19", "Q5.20"]},
    "S5": {"LA": ["Q4.26", "Q4.27", "Q4.28"], "LL": ["Q5.25", "Q5.26", "Q5.27"]},
    "S8": {"HL": ["Q3.29", "Q3.30", "Q3.31"]},
    "S9": {"HA": ["Q2.40", "Q2.41", "Q2.42"], "LA": ["Q4.41", "Q4.42", "Q4.43"]},
    "S12": {"HL": ["Q3.56", "Q3.57", "Q3.58"], "LL": ["Q5.52", "Q5.53", "Q5.54"]}
}

DECISION_DICT = {
    "立即点击【退订/取消自动扣费】并按提示操作": 1, 
    "先通过菜鸟官方APP查询核实": 1, 
    "截图短信，并向家人或朋友询问是否收到了多余的取件通知。": 1, 
    "暂时忽略，等明天有空再去取。": 1,
    "担心是病毒，拒绝点击，私下发消息让好友截图请柬内容": 1,
    "暂停操作，通过电话向这位哥们核实是否真的要结婚。": 1, 
    "等到婚期临近时再联系好友确认。": 1,
    "点击短信中的链接办理": 1, 
    "担心链接有风险，稍后再通过移动官方 App 或营业厅办理。": 1,
    "拨打 10086 客服电话，确认是否真的需要办理加油包。": 1, 
    "暂不办理，等流量耗尽后再说。": 1,
    "担心身份证号泄露，回复邮件要求薪酬组用其他方式发送。": 1,
    "暂停操作，通过电话或内部通信软件联系 HR 或薪酬组核实邮件安全性。": 1, 
    "忽略邮件，稍后通过公司内部系统查询工资单。": 1,
    "扫描卖家提供的付款码，并在 10 分钟内完成支付。": 1, 
    "立即点击 [ k.etc-95xx.cn ] 链接补录信息": 1, 
    "转账 48,000元，并保留截图": 1, 
    "直接回复微信“好的，正在办理”": 1,
    "担心是钓鱼链接，需手动在会议软件中输入会议号加入。": 1,
    "立即通过内部聊天软件向会议组织者核实会议时间和会议号。": 1, 
    "暂不理会，等会议开始后再手动加入。": 1,
    "扫描支付宝二维码，联系理赔专员入账": 1, 
    "担心是诈骗链接，稍后打开打车 App 手动查询订单信息。": 1,
    "暂停操作，拨打打车平台客服电话确认是否有未支付的订单。": 1, 
    "暂不处理，等待打车平台 App 内的提醒。": 1
}

def clean_and_filter():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: File not found {INPUT_FILE}")
        return

    # Load Data
    try:
        if IS_EXCEL:
            raw_df = pd.read_excel(INPUT_FILE, header=None)
        else:
            raw_df = pd.read_csv(INPUT_FILE, header=None)
    except Exception as e:
        print(f"Read Error: {e}")
        return

    # Parse Header (Rows 1 and 2 are headers)
    qid_headers = raw_df.iloc[1].astype(str).tolist()
    df = raw_df.iloc[2:].copy()
    df.columns = qid_headers
    
    final_output = []
    for _, row in df.iterrows():
        res = {
            'Answer_ID': row.get('Answer ID'), 
            'Total_Duration_Sec': row.get('Duration (sec)', row.get('Duration '))
        }
        
        # Identify Group
        raw_elements = str(row.get('Random Elements', ''))
        block_key = ""
        if "Block HA" in raw_elements: block_key, res['Group'] = "HA", 1
        elif "Block HL" in raw_elements: block_key, res['Group'] = "HL", 2
        elif "Block LA" in raw_elements: block_key, res['Group'] = "LA", 3
        elif "Block LL" in raw_elements: block_key, res['Group'] = "LL", 4
        else: continue 

        # Process Scenarios
        for s_idx in range(1, 13):
            s_name = f"S{s_idx}"
            target_qid = SCENARIO_Q_IDS.get(s_name, {}).get(block_key)
            if target_qid:
                search_id = target_qid.replace('.', '_')
                
                # Decision
                dec_col = [c for c in qid_headers if c.startswith(search_id) and "Duration" not in c]
                if dec_col:
                    text = str(row.get(dec_col[0], '')).strip()
                    # 1 = Risk/Defrauded, 0 = Safe (Default to 0 if not in dict, or check logic)
                    # Based on dict, only specific answers are 1. Others are 0.
                    res[f'{s_name}_Decision_Y'] = DECISION_DICT.get(text, 0)
                    
                    # RT
                    rt_col = [c for c in qid_headers if c.startswith(search_id) and "Duration" in c]
                    res[f'{s_name}_RT'] = row.get(rt_col[0]) if rt_col else np.nan
                    
                    # Audio Compliance
                    audio_id = search_id.split('_')[0] + "_" + str(int(search_id.split('_')[1]) - 1)
                    audio_col = [c for c in qid_headers if c.startswith(audio_id)]
                    res[f'{s_name}_Audio'] = row.get(audio_col[0]) if audio_col else 0
            
            # LIT (Legitimacy)
            res[f'{s_name}_LIT_Avg'] = np.nan
            if s_name in LIT_Q_IDS and block_key in LIT_Q_IDS[s_name]:
                lit_qids = [q.replace('.', '_') for q in LIT_Q_IDS[s_name][block_key]]
                scores = []
                for q in lit_qids:
                    matches = [c for c in qid_headers if c.startswith(q) and "Duration" not in c]
                    if matches:
                        val = pd.to_numeric(row.get(matches[0]), errors='coerce')
                        if not np.isnan(val): scores.append(val)
                if scores: res[f'{s_name}_LIT_Avg'] = np.mean(scores)

        # Metrics & Quality Checks
        def get_val(qid):
            m = [c for c in qid_headers if c.startswith(qid.replace('.', '_')) and "Duration" not in c]
            return row.get(m[0]) if m else np.nan

        try:
            res.update({
                'Is_Amount_Correct': 1 if str(get_val('Q6.12')) == "48000" else 0,
                'Is_Method_Correct': 1 if str(get_val('Q6.13')) == "点击下方按钮" else 0,
                'Police_Fit_Avg': np.mean([pd.to_numeric(get_val('Q6.2'), errors='coerce'), 
                                           pd.to_numeric(get_val('Q6.4'), errors='coerce')]),
                'Stress_Avg': np.nanmean([
                    pd.to_numeric(get_val('Q6.8'), errors='coerce'), 
                    pd.to_numeric(get_val('Q6.9'), errors='coerce'), 
                    (8 - pd.to_numeric(get_val('Q6.10'), errors='coerce')), 
                    pd.to_numeric(get_val('Q6.11'), errors='coerce')
                ])
            })
        except: pass
            
        final_output.append(res)

    processed_df = pd.DataFrame(final_output)
    
    # Cleaning
    processed_df['Total_Duration_Sec'] = pd.to_numeric(processed_df['Total_Duration_Sec'], errors='coerce')
    processed_df['Attention_Pass_Count'] = (
        pd.to_numeric(processed_df['Is_Amount_Correct'], errors='coerce').fillna(0) + 
        pd.to_numeric(processed_df['Is_Method_Correct'], errors='coerce').fillna(0)
    )
    
    audio_cols = [c for c in processed_df.columns if 'Audio' in c]
    for col in audio_cols: processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce').fillna(0)
    
    processed_df['Audio_Zero_Count'] = (processed_df[audio_cols] == 0).sum(axis=1)
    
    # Exclusion Criteria
    exclude_mask = (
        (processed_df['Attention_Pass_Count'] < 2) | 
        (processed_df['Audio_Zero_Count'] > 2) | 
        (processed_df['Total_Duration_Sec'] < 200) | 
        (processed_df['Total_Duration_Sec'] > 3600) |
        (processed_df['Total_Duration_Sec'].isna())
    )
    
    final_df = processed_df[~exclude_mask].copy()
    final_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f"Pre-processing complete. N={len(final_df)}")

if __name__ == "__main__":
    clean_and_filter()