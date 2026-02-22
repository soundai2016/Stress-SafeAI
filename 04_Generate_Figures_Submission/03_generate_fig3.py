import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.lines as mlines
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats, signal

# =============================================================================
# 1. Global Configuration & Unified Color Constants (Science Style)
# =============================================================================

OUT_DIR = "figures"
if not os.path.exists(OUT_DIR): os.makedirs(OUT_DIR)

# --- Applied User Configuration ---
CM = 1/2.54
FIG_WIDTH_INCH = 18.0 * CM
FIG_HEIGHT_INCH = 22.0 * CM 

# High Contrast Palette 
C_RATE      = "#990000"  # Red (High Stress)
C_TEMP      = "#D55E00"  # Orange/Red
C_PM        = "#0072B2"  # Blue (Primary/AI)
C_MOBILITY  = "#009E73"  # Teal (Low Stress)
C_JOINT     = "#E69F00"  # Amber (Mid Stress)
C_WHITE     = "#FFFFFF"
C_BLACK     = "#222222"
C_NEUTRAL   = "#4D4D4D"
C_SUBTLE    = "#F0F0F0"

# Font Settings
FONT_S = 7
FONT_M = 8
FONT_L = 9
FONT_XL = 10

# Stress Condition Colors (Low, Mid, High)
STRESS_COLORS = [C_MOBILITY, C_JOINT, C_RATE]

# --- Plot Settings ---
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_S,
    "axes.labelsize": FONT_M,
    "axes.titlesize": FONT_L,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": C_BLACK,
    "figure.facecolor": C_WHITE,
    "figure.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

def _load(p):
    return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else {}

def _clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis='both', which='major', length=3, pad=2)

def _panel_label(ax, label):
    ax.text(-0.05, 1.15, label, transform=ax.transAxes, 
            fontsize=FONT_XL, fontweight="bold", color=C_BLACK, va='top', ha='right')

def _add_chart_title(ax, title):
    ax.set_title(title, fontsize=FONT_L, fontweight="bold", pad=8, color=C_BLACK, loc='center')

# =============================================================================
# 2. Drawing Tools
# =============================================================================
def draw_audio_waveform_spectrogram(ax, x, y, w, h, ec=C_PM):
    ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc=C_WHITE, ec=ec, lw=0.8))
    
    pad_x, pad_y = w * 0.08, h * 0.08
    gap = h * 0.05
    x0, y_spec = x + pad_x, y + pad_y
    w_in = w - 2 * pad_x
    h_spec = (h - 2 * pad_y - gap) * 0.70
    h_wave = (h - 2 * pad_y - gap) * 0.30
    y_wave = y_spec + h_spec + gap

    rng = np.random.RandomState(42)
    n_pts = 400
    t = np.linspace(0, 1, n_pts)
    
    env = 0.5 * (np.sin(3 * np.pi * t) + 1.5) * np.exp(-2 * (t - 0.5)**2)
    carrier = np.sin(2 * np.pi * 30 * t) + 0.3 * np.sin(2 * np.pi * 60 * t)
    sig = env * carrier + 0.05 * rng.randn(n_pts)
    sig /= np.max(np.abs(sig))

    n_freqs = 64
    S = np.zeros((n_freqs, n_pts))
    for h_idx in [1, 2, 4]: 
        f_base = 10 * h_idx
        for i in range(n_pts):
            f_loc = int(f_base + 3 * np.sin(6 * np.pi * t[i]))
            if 0 <= f_loc < n_freqs:
                S[f_loc-1:f_loc+2, i] += env[i] * (0.8 / h_idx)
    
    S += 0.02 * rng.rand(n_freqs, n_pts)
    
    cmap = LinearSegmentedColormap.from_list("spec", [C_WHITE, "#9ECAE1", "#4292C6", "#084594"])

    ax_w = ax.inset_axes([x0, y_wave, w_in, h_wave], transform=ax.transData)
    ax_w.plot(t, sig, color=ec, lw=0.5)
    ax_w.set_xlim(0, 1)
    ax_w.set_ylim(-1.1, 1.1)
    ax_w.axis('off')

    ax_s = ax.inset_axes([x0, y_spec, w_in, h_spec], transform=ax.transData)
    ax_s.imshow(S, origin='lower', aspect='auto', cmap=cmap, interpolation='bilinear', extent=[0, 1, 0, 1])
    ax_s.axis('off')

def draw_mechanism_pipeline(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); _clean_axes(ax); ax.axis('off')
    vs = 1.6; vm = lambda y: 0.5 + (y - 0.5) * vs; vz = lambda h: h * vs
    arr_main = dict(arrowstyle="-|>", mutation_scale=10, color=C_NEUTRAL, lw=1.0)
    arr_sub = dict(arrowstyle="-|>", mutation_scale=8, color=C_NEUTRAL, lw=0.8)

    in_x, in_y, in_w, in_h = 0.02, vm(0.22), 0.13, vz(0.56)
    proc_x, proc_y, proc_w, proc_h = 0.23, vm(0.22), 0.22, vz(0.56)
    tl_x, tl_y, tl_w, tl_h = 0.53, vm(0.22), 0.21, vz(0.56)
    out_x, out_y, out_w, out_h = 0.79, vm(0.26), 0.16, vz(0.48)
    y_mid = vm(0.50)

    draw_audio_waveform_spectrogram(ax, in_x, in_y, in_w, in_h, ec=C_PM)
    ax.text(in_x+in_w/2, vm(0.16), "Dialogue Recording", ha="center", fontsize=FONT_S, color=C_NEUTRAL)

    gap_v = vz(0.03); sub_h = (proc_h - gap_v) / 2; asr_y = proc_y; ac_y = proc_y + sub_h + gap_v
    split_x = (in_x + in_w + proc_x) / 2
    ax.plot([in_x+in_w, split_x], [y_mid, y_mid], color=C_NEUTRAL, lw=1.0)
    ax.annotate("", xy=(proc_x, ac_y+sub_h/2), xytext=(split_x, y_mid), arrowprops=arr_main)
    ax.annotate("", xy=(proc_x, asr_y+sub_h/2), xytext=(split_x, y_mid), arrowprops=arr_main)

    for y, title, col, items in [(ac_y, "Acoustic Analysis", C_MOBILITY, ["Denoising", "Spectral Features", "Prosody"]), 
                                 (asr_y, "ASR + Diarization", C_PM, ["VAD / Segmentation", "Transcription", "Lexical Cues"])]:
        ax.add_patch(patches.FancyBboxPatch((proc_x, y), proc_w, sub_h, boxstyle="round,pad=0.01", fc=C_WHITE, ec=col, lw=0.8))
        ax.text(proc_x+proc_w/2, y+sub_h-vz(0.04), title, ha="center", fontsize=FONT_S, fontweight='bold', color=col)
        ax.text(proc_x+0.01, y+sub_h/2-vz(0.02), "\n".join([f"• {i}" for i in items]), ha="left", va="center", fontsize=FONT_S, color=C_NEUTRAL, linespacing=1.3)

    ax.annotate("", xy=(tl_x, tl_y+tl_h*0.7), xytext=(proc_x+proc_w+0.005, ac_y+sub_h/2), arrowprops=arr_sub)
    ax.annotate("", xy=(tl_x, tl_y+tl_h*0.3), xytext=(proc_x+proc_w+0.005, asr_y+sub_h/2), arrowprops=arr_sub)

    ax.add_patch(patches.FancyBboxPatch((tl_x, tl_y), tl_w, tl_h, boxstyle="round,pad=0.01", fc=C_WHITE, ec=C_NEUTRAL, lw=0.6))
    ax.text(tl_x+tl_w/2, tl_y+tl_h-vz(0.035), "Turn-level Alignment", ha="center", fontsize=FONT_S, fontweight='bold', color=C_NEUTRAL)
    
    lane_h = vz(0.05); y_ag = tl_y + tl_h*0.65; y_hu = tl_y + tl_h*0.25; ix = tl_x + 0.04; iw = tl_w - 0.05
    ax.text(tl_x+0.005, y_ag+lane_h/2, "AI Agent", ha="left", va="center", fontsize=FONT_S, color=C_PM, rotation=90)
    ax.text(tl_x+0.005, y_hu+lane_h/2, "Human", ha="left", va="center", fontsize=FONT_S, color=C_MOBILITY, rotation=90)
    
    for y in [y_ag, y_hu]: ax.add_patch(patches.Rectangle((ix, y), iw, lane_h, fc=C_SUBTLE, ec="none"))
    ax.add_patch(patches.FancyBboxPatch((ix, y_ag), iw*0.3, lane_h, boxstyle="round,pad=0.002", fc=C_PM, alpha=0.8))
    ax.add_patch(patches.FancyBboxPatch((ix+iw*0.6, y_ag), iw*0.3, lane_h, boxstyle="round,pad=0.002", fc=C_PM, alpha=0.8))
    ax.add_patch(patches.FancyBboxPatch((ix+iw*0.25, y_hu), iw*0.2, lane_h, boxstyle="round,pad=0.002", fc=C_MOBILITY, alpha=0.8))
    
    ax.add_patch(patches.Rectangle((ix+iw*0.25, y_hu), iw*0.05, (y_ag+lane_h)-y_hu, fc=C_JOINT, alpha=0.3, hatch='////'))
    ax.text(ix+iw*0.275, y_ag+lane_h+vz(0.02), "Overlap", ha="center", fontsize=FONT_S-1, color=C_JOINT, fontweight='bold')
    ax.annotate("", xy=(out_x-0.005, y_mid), xytext=(tl_x+tl_w+0.005, y_mid), arrowprops=arr_main)

    ax.add_patch(patches.FancyBboxPatch((out_x, out_y), out_w, out_h, boxstyle="round,pad=0.01", fc="#E0F2F1", ec=C_MOBILITY, lw=1.0))
    ax.text(out_x+out_w/2, out_y+out_h-vz(0.05), "Cognitive Markers", ha="center", fontsize=FONT_S, fontweight='bold', color=C_MOBILITY)
    markers = [("Latency", r"$\uparrow$ Stress"), ("Pause Ratio", r"$\uparrow$ Load"), ("Disfluency", r"$\uparrow$ Error"), ("Pitch Var", r"$\uparrow$ Arousal"), ("Turn-taking", r"$\downarrow$ Sync")]
    yy = out_y + out_h - vz(0.12)
    for name, eff in markers:
        ax.text(out_x+0.01, yy, name, ha="left", fontsize=FONT_S, color=C_NEUTRAL) 
        ax.text(out_x+out_w-0.01, yy, eff, ha="right", fontsize=FONT_S, color=C_RATE, fontweight='bold')
        yy -= vz(0.07)

def calculate_cohens_d(group1, group2):
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2: return 0
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (np.mean(group1) - np.mean(group2)) / pooled_sd if pooled_sd > 0 else 0

def draw_enriched_forest_plot(ax, beh_data):
    metrics_order = beh_data.get("metrics_order", [])[:6]
    labels, means, colors = [], [], []
    
    label_map = {
        "recipient_char_rate": "Speech Rate", 
        "recipient_filler_density": "Filler Density",
        "first_response_latency": "1st Latency", 
        "avg_latency": "Avg Latency",
        "total_turns": "Total Turns", 
        "turn_taking_rate": "Turn-taking"
    }

    rc = beh_data.get("raincloud", {})
    for k in metrics_order:
        item = rc.get(k, {})
        vals_high = np.array(item.get("High", {}).get("values", []))
        vals_low = np.array(item.get("Low", {}).get("values", []))
        
        if "latency" in k.lower() or "filler" in k.lower():
            vals_high /= 10.0; vals_low /= 10.0
            
        if len(vals_high) > 0 and len(vals_low) > 0:
            d = calculate_cohens_d(vals_high, vals_low)
            means.append(d)
            labels.append(label_map.get(k, k))
            colors.append(C_RATE if d > 0 else C_PM)

    y_pos = np.arange(len(labels))

    ax.axvspan(-0.2, 0.2, color=C_SUBTLE, alpha=0.3, zorder=0)
    ax.axvspan(0.2, 0.5, color=C_JOINT, alpha=0.1, zorder=0)
    ax.axvspan(0.5, 1.0, color=C_RATE, alpha=0.1, zorder=0)
    ax.axvline(0, color=C_BLACK, linestyle='-', linewidth=0.8)
    
    ax.hlines(y_pos, 0, means, color=C_NEUTRAL, lw=1.2, zorder=3)
    ax.scatter(means, y_pos, s=40, c=colors, edgecolors=C_WHITE, lw=0.5, zorder=5)
    
    for i, m in enumerate(means):
        x_pos = m / 2
        y_offset = 0.25  
        
        ax.text(x_pos, i - y_offset, f"{m:.2f}", 
                va='center', ha='center', 
                fontsize=FONT_S - 2, 
                fontweight='bold', 
                color=colors[i])

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=FONT_S, rotation=45, ha='right')
    ax.invert_yaxis() 

    high_legend = mlines.Line2D([], [], color=C_RATE, marker='o', linestyle='None',
                                markersize=7, label='High > Low')
    low_legend = mlines.Line2D([], [], color=C_PM, marker='o', linestyle='None',
                               markersize=7, label='Low > High')
    
    ax.legend(handles=[high_legend, low_legend], 
              loc='lower right',  
              fontsize=FONT_S, 
              frameon=True,
              edgecolor=C_SUBTLE)

    # ax.set_xlabel("Standardized Effect Size (Cohen's d)\nHigh vs. Low Stress", fontsize=FONT_M)
    ax.set_xlabel("Standardized Effect Size (Cohen's d)", fontsize=FONT_M)
    ax.set_xlim(-0.05, 0.10) 
    _clean_axes(ax)
    
def raincloud_unified(ax, data_list, pos, colors, ymax=None):
    if not data_list: return
    parts = ax.violinplot(data_list, positions=pos, widths=0.5, showextrema=False)
    for i, b in enumerate(parts['bodies']):
        b.set_facecolor(colors[i])
        b.set_alpha(0.3)
    
    bp = ax.boxplot(data_list, positions=pos, widths=0.1, showfliers=False, patch_artist=True, zorder=10)
    for i, box in enumerate(bp['boxes']):
        box.set_facecolor(C_WHITE); box.set_edgecolor(colors[i]); box.set_linewidth(0.8)
    for element in ['whiskers', 'caps', 'medians']: plt.setp(bp[element], color=C_NEUTRAL, linewidth=0.8)

    for i, d in enumerate(data_list):
        d = np.array(d); x_jitter = np.random.normal(pos[i], 0.04, len(d))
        if ymax: 
            mask = d <= ymax
            d = d[mask]; x_jitter = x_jitter[mask]
        ax.scatter(x_jitter, d, s=1.5, color=colors[i], alpha=0.3, edgecolors='none', zorder=5, rasterized=True)
    if ymax: ax.set_ylim(top=ymax)

# =============================================================================
# MAIN FIGURE
# =============================================================================

def create_fig3():
    print(f">>> Generating Figure 3 ({FIG_WIDTH_INCH:.2f}x{FIG_HEIGHT_INCH:.2f} inch)...")
    
    eff = _load("result/plot_intervention_effect_stress.json")
    sim = _load("result/plot_policy_simulation.json")
    beh = _load("result/plot_behavioral_responsiveness.json")

    fig = plt.figure(figsize=(FIG_WIDTH_INCH, FIG_HEIGHT_INCH), dpi=600) 
    gs = gridspec.GridSpec(4, 6, height_ratios=[1.2, 1.0, 1.0, 1.0], hspace=0.45, wspace=0.9)
    
    # Row 1: A
    ax_a = fig.add_subplot(gs[0, :])
    draw_mechanism_pipeline(ax_a)
    _add_chart_title(ax_a, "Automated Intervention Architecture & Feature Pipeline")
    _panel_label(ax_a, "A")

    # Row 2: B, C, D
    ax_b = fig.add_subplot(gs[1, 0:2])
    grps = eff.get("groups", [])
    vals = eff.get("late_per_100k", [])
    if grps:
        yerr = [np.array(vals)-np.array(eff.get("ci_low",[])), np.array(eff.get("ci_high",[]))-np.array(vals)]
        ax_b.bar(grps, vals, yerr=yerr, color=C_PM, capsize=2, width=0.5, alpha=0.9, lw=0.6)
        _add_chart_title(ax_b, "Treatment Effects")
        ax_b.set_ylabel("LATE (Prevented per 100k)", fontsize=FONT_M)
        ax_b.axhline(0, color=C_BLACK, lw=0.5)
        _panel_label(ax_b, "B")
        _clean_axes(ax_b)

    ax_c = fig.add_subplot(gs[1, 2:4])
    draw_enriched_forest_plot(ax_c, beh)
    _add_chart_title(ax_c, "Behavioral Shifts")
    _panel_label(ax_c, "C")

    ax_d = fig.add_subplot(gs[1, 4:6])
    prof = beh.get("profile", [])
    
    # Enforce exactly 8 items if available (matching 06 logic)
    if len(prof) > 8: prof = prof[:8]
    
    if prof:
        lbs = [p["label"] for p in prof]
        v_agent = [p["agent_mean"] for p in prof]
        v_recip = [p["recipient_mean"] for p in prof]
        
        y = np.arange(len(lbs))
        width = 0.35
        
        # Plot Agent (C_TEMP) and Recipient (C_PM)
        ax_d.barh(y + width/2, v_agent, height=width, label="AI Agent", color=C_TEMP, alpha=0.8)
        ax_d.barh(y - width/2, v_recip, height=width, label="Human Recipient", color=C_PM, alpha=0.8)
        
        ax_d.set_yticks(y)
        ax_d.set_yticklabels(lbs, fontsize=FONT_S, rotation=-45)
        ax_d.set_xlabel("Normalized Response Intensity", fontsize=FONT_M)
        
        # Explicit alignment: Range -0.5 to 7.5 fits 8 items (0..7)
        ax_d.set_ylim(-0.6, len(lbs)-0.4)
        ax_d.invert_yaxis() # Puts index 0 at Top
        
        ax_d.legend(fontsize=FONT_S, frameon=False, loc='lower right')
        _add_chart_title(ax_d, "Interaction Profile")
        
    _panel_label(ax_d, "D")
    _clean_axes(ax_d)

    # Rows 3 & 4: Behavioral (E-J)
    rc_data = beh.get("raincloud", {})
    metrics = beh.get("metrics_order", list(rc_data.keys()))[:6]
    labels_list = "EFGHIJ"

    for i, k in enumerate(metrics):
        r_idx = 2 + (i // 3)
        c_start = (i % 3) * 2
        ax = fig.add_subplot(gs[r_idx, c_start:c_start+2])
        
        item = rc_data.get(k, {})
        data_list = []
        for g in ["Low", "Mid", "High"]:
             raw = item.get(g, {}).get("values", [])
             v_adj = [v/10.0 for v in raw] if "latency" in k.lower() or "filler" in k.lower() else raw
             data_list.append(v_adj)
        
        ymax = np.max([np.max(d) for d in data_list if len(d)])/2.0 if i in [2, 3] and any(len(d) for d in data_list) else None
        raincloud_unified(ax, data_list, [1, 2, 3], STRESS_COLORS, ymax)
        
        # Means trend
        means = [np.mean(d) if len(d) > 0 else 0 for d in data_list]
        ax.plot([1, 2, 3], means, color=C_NEUTRAL, ls=':', lw=0.8, zorder=20)
        ax.scatter([1, 2, 3], means, c=C_BLACK, marker='D', s=12, zorder=21)

        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Low", "Mid", "High"], fontsize=FONT_S)
        
        label_map = {
            "recipient_char_rate": "Speech Rate (char/s)", "recipient_filler_density": "Filler Density",
            "first_response_latency": "1st Latency (s)", "avg_latency": "Avg Turn Latency (s)",
            "total_turns": "Total Turns", "turn_taking_rate": "Turn-taking (t/min)"
        }
        _add_chart_title(ax, label_map.get(k, k))
        _panel_label(ax, labels_list[i])
        _clean_axes(ax)

    plt.subplots_adjust(left=0.08, right=0.96, top=0.96, bottom=0.06)
    plt.savefig(os.path.join(OUT_DIR, "Figure_03_Mechanism.png"))
    plt.savefig(os.path.join(OUT_DIR, "Figure_03_Mechanism.pdf"))
    print("Figure 3 Generated successfully.")

if __name__ == "__main__":
    create_fig3()