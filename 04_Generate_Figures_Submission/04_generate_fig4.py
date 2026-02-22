import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

# =============================================================================
# 1. Configuration & Styling (Applied User Configuration)
# =============================================================================

CM = 1/2.54
FIG_WIDTH_INCH = 18.0 * CM
FIG_HEIGHT_INCH = 22.0 * CM 

# High Contrast Palette 
C_RATE      = "#990000"  # Red (High Stress / Unfriendly)
C_TEMP      = "#D55E00"  # Vermilion (Alternative High)
C_PM        = "#0072B2"  # Blue (Primary / Standard / Friendly)
C_MOBILITY  = "#009E73"  # Teal (Low Stress / Alternative)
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

OUT_DIR = "figures"
if not os.path.exists(OUT_DIR): os.makedirs(OUT_DIR)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': FONT_S,
    'axes.titlesize': FONT_L,
    'axes.labelsize': FONT_M,
    'axes.linewidth': 0.6,
    'axes.edgecolor': C_BLACK,
    'lines.linewidth': 1.0,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': False,
    'xtick.bottom': True,
    'ytick.left': True,
    'pdf.fonttype': 42,
    'text.color': C_BLACK
})

# =============================================================================
# 2. Helper Functions
# =============================================================================

def _load(p):
    if not os.path.exists(p):
        print(f"[WARN] File not found: {p}")
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def _panel_label(ax, label):
    ax.text(-0.15, 1.05, label, transform=ax.transAxes, 
            fontsize=FONT_XL, fontweight="bold", va="bottom", ha="right", color=C_BLACK)

def _clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# --- Drawing Helpers (Existing for Panels A-F) ---

def raincloud(ax, data_list, pos, colors, ymax=None):
    if not data_list: return
    
    # Violin
    parts = ax.violinplot(data_list, positions=pos, widths=0.6, showextrema=False)
    for i, b in enumerate(parts['bodies']):
        b.set_facecolor(colors[i % len(colors)])
        b.set_alpha(0.3)
    
    # Boxplot
    bp = ax.boxplot(data_list, positions=pos, widths=0.1, showfliers=False, 
                    patch_artist=True, zorder=10)
    for i, box in enumerate(bp['boxes']):
        box.set_facecolor('white')
        box.set_edgecolor(colors[i % len(colors)])
        box.set_linewidth(0.8)
    for element in ['whiskers', 'caps', 'medians']:
        plt.setp(bp[element], color=C_NEUTRAL, linewidth=0.8)

    # Scatter
    for i, d in enumerate(data_list):
        d = np.array(d)
        x_jitter = np.random.normal(pos[i], 0.04, len(d))
        color = colors[i % len(colors)]
        
        if ymax is not None:
            mask_out = d > ymax
            d_in = d[~mask_out]
            x_in = x_jitter[~mask_out]
            d_out = d[mask_out]
            x_out = x_jitter[mask_out]
            
            ax.scatter(x_in, d_in, s=3, color=color, alpha=0.4, edgecolors='none', zorder=5)
            if len(d_out) > 0:
                y_outliers = np.full(d_out.shape, ymax) 
                ax.scatter(x_out, y_outliers, s=3, color=color, marker='^', alpha=0.6, edgecolors='none', zorder=5, clip_on=False)
        else:
            ax.scatter(x_jitter, d, s=3, color=color, alpha=0.4, edgecolors='none', zorder=5)

    if ymax is not None:
        ax.set_ylim(top=ymax)

def bar_scatter(ax, data_list, pos, colors, ylabel, ymax=None):
    # This is for Panels E/F (grouped data structure)
    means = [np.mean(d) if len(d) > 0 else 0 for d in data_list]
    cis = [1.96 * np.std(d) / np.sqrt(len(d)) if len(d) > 0 else 0 for d in data_list]
    
    for i, (m, p) in enumerate(zip(means, pos)):
        color = colors[i % len(colors)]
        ax.bar(p, m, width=0.6, color=color, alpha=0.25, edgecolor=color, linewidth=0.6, zorder=1)
        ax.errorbar(p, m, yerr=cis[i], fmt='none', ecolor=C_NEUTRAL, elinewidth=1.2, capsize=3, zorder=20)
        
        d = np.array(data_list[i])
        x_jitter = np.random.normal(p, 0.08, len(d))
        
        if ymax is not None:
            mask_out = d > ymax
            d_in = d[~mask_out]
            x_in = x_jitter[~mask_out]
            d_out = d[mask_out]
            x_out = x_jitter[mask_out]
            
            ax.scatter(x_in, d_in, s=3, color=color, alpha=0.35, edgecolors='none', zorder=10)
            if len(d_out) > 0:
                y_outliers = np.full(d_out.shape, ymax)
                ax.scatter(x_out, y_outliers, s=3, color=color, marker='^', alpha=0.5, edgecolors='none', zorder=10, clip_on=False)
        else:
            ax.scatter(x_jitter, d, s=3, color=color, alpha=0.35, edgecolors='none', zorder=10)
            
    ax.set_ylabel(ylabel)
    if ymax is not None:
        ax.set_ylim(top=ymax)

# --- New Helper for Panels G-I: Bar + Scatter + Sig ---

def draw_bar_scatter_styled(ax, data, ylabel, title, colors, rots=0):
    """
    Draws a bar chart with overlaid scatter points and significance brackets.
    Replaces the violin plot for clearer mean comparison.
    """
    # 1. Extract Data
    d1 = np.array(data.get('data_1', []))
    d2 = np.array(data.get('data_2', []))
    
    if len(d1) == 0 or len(d2) == 0:
        ax.text(0.5, 0.5, "No Data", ha='center', va='center')
        return

    dataset = [d1, d2]
    labels = [data.get('label_1', ''), data.get('label_2', '')]
    p_val = data.get('p_val', 1.0)
    
    # Calculate Stats
    means = [np.mean(d) for d in dataset]
    # 95% CI = 1.96 * SE
    cis = [1.96 * np.std(d) / np.sqrt(len(d)) for d in dataset]
    
    inds = np.arange(len(dataset))
    
    # 2. Draw Bars & Error Bars
    for i, (m, ci) in enumerate(zip(means, cis)):
        color = colors[i % len(colors)]
        # Bar: lighter alpha to let dots show
        ax.bar(inds[i], m, width=0.6, color=color, alpha=0.3, edgecolor=color, linewidth=0.8, zorder=1)
        # Error Bar
        ax.errorbar(inds[i], m, yerr=ci, fmt='none', ecolor=C_BLACK, elinewidth=1.2, capsize=4, zorder=20)

    # 3. Draw Scatter Points
    for i, d in enumerate(dataset):
        color = colors[i % len(colors)]
        # Jitter x
        x_jitter = np.random.normal(inds[i], 0.05, len(d))
        # Scatter: slightly darker alpha
        ax.scatter(x_jitter, d, s=4, color=color, alpha=0.5, edgecolors='none', zorder=10)

    # 4. Significance Bracket
    # Determine bracket height
    y_max_data = max([np.max(d) for d in dataset])
    y_max_bar = max([m + c for m, c in zip(means, cis)])
    # Ensure bracket is above both data points and error bars
    top_limit = max(y_max_data, y_max_bar)
    
    y_range = top_limit - min([np.min(d) for d in dataset])
    if y_range == 0: y_range = 1.0
    
    h_bracket = top_limit + (y_range * 0.1)
    h_tips = h_bracket - (y_range * 0.02)

    sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
    
    # Draw bracket
    ax.plot([0, 0, 1, 1], [h_tips, h_bracket, h_bracket, h_tips], lw=0.8, color=C_BLACK)
    ax.text(0.5, h_bracket + (y_range * 0.02), sig, ha='center', va='bottom', fontsize=FONT_S, color=C_BLACK)

    # 5. Formatting
    ax.set_xticks(inds)
    ax.set_xticklabels(labels, rotation=rots, fontsize=FONT_S)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc='left', fontweight='bold', fontsize=FONT_L)
    
    # Set y limit to fit bracket nicely
    ax.set_ylim(bottom=min([np.min(d) for d in dataset]) - 0.5, top=h_bracket + (y_range * 0.15))
    
    _clean_axes(ax)

# =============================================================================
# 3. Main Generator
# =============================================================================

def create_fig4():
    # Load Data
    manip = _load("result/manipulation_check_results.json")
    exp2 = _load("result/hypothesis_testing_results.json")
    exp1 = _load("result/experiment_results.json") # Loaded for Panels A, B, C (was G, H, I)
    
    if not manip or not exp2:
        print("[Error] Essential data missing for Fig 4")
        return

    # Create Figure with 3 Rows
    fig = plt.figure(figsize=(FIG_WIDTH_INCH, FIG_HEIGHT_INCH))
    # Grid: 3 rows x 3 columns
    gs = gridspec.GridSpec(3, 3, hspace=0.6, wspace=0.35)
    
    # Colors Config
    cols_voice = [C_PM, C_TEMP]         # Blue (Gen/Standard), Vermilion (Auth)
    cols_stress = [C_MOBILITY, C_RATE]  # Teal (Low), Red (High)
    
    # Order: Low_Gen, Low_Auth, High_Gen, High_Auth
    order = ["Low_Gen", "Low_Auth", "High_Gen", "High_Auth"]
    # Outcome colors mapped to Voice: [Blue, Vermilion, Blue, Vermilion]
    cols_outcome = [C_PM, C_TEMP, C_PM, C_TEMP]

    # --- Row 1: Additional Factors (Old G, H, I -> New A, B, C) ---
    # Using draw_bar_scatter_styled (Bar + Scatter + Error Bars)
    
    d1 = exp1.get('experiment_a', {})
    d2 = exp1.get('experiment_b', {})

    # New Panel A: Dialect Effect (was G)
    ax0 = fig.add_subplot(gs[0, 0])
    # Colors: Standard (Blue) vs Dialect/Auth (Vermilion)
    draw_bar_scatter_styled(ax0, d1.get('panel_a'), 'Schema Fit', 'Dialect Effect', [C_PM, C_TEMP])
    _panel_label(ax0, "A")

    # New Panel B: Tone Effect (was H)
    ax1 = fig.add_subplot(gs[0, 1])
    # Friendly (Blue) vs Unfriendly (Red)
    draw_bar_scatter_styled(ax1, d1.get('panel_b'), 'Schema Fit', 'Tone Effect', [C_PM, C_RATE])
    _panel_label(ax1, "B")

    # New Panel C: Assertiveness (was I)
    ax2 = fig.add_subplot(gs[0, 2])
    # Low (Blue) vs High (Vermilion) Assertiveness
    draw_bar_scatter_styled(ax2, d2.get('panel_c'), 'Schema Fit', 'Assertiveness', [C_PM, C_TEMP], rots=15)
    _panel_label(ax2, "C")
    
    # --- Row 2: Manipulation Checks (Old A, B, C -> New D, E, F) ---
    
    # New Panel D: Urgency (Stress Check) (was A)
    ax3 = fig.add_subplot(gs[1, 0])
    d_urg = manip.get("variables", {}).get("Stress_Avg", {}).get("distributions", {}).get("by_stress", {})
    raincloud(ax3, [d_urg.get("Low", []), d_urg.get("High", [])], [1, 2], cols_stress)
    ax3.set_xticks([1, 2]); ax3.set_xticklabels(["Low", "High"])
    ax3.set_ylabel("Rating (1-7)")
    ax3.set_title("Perceived Urgency", loc='left', fontweight='bold')
    _panel_label(ax3, "D")
    _clean_axes(ax3)
    
    # New Panel E: Schema Fit (Voice Check) (was B)
    ax4 = fig.add_subplot(gs[1, 1])
    d_fit = manip.get("variables", {}).get("Police_Fit_Avg", {}).get("distributions", {}).get("by_voice", {})
    raincloud(ax4, [d_fit.get("Gen", []), d_fit.get("Auth", [])], [1, 2], cols_voice)
    ax4.set_xticks([1, 2]); ax4.set_xticklabels(["Generic", "Authority"])
    ax4.set_ylabel("Rating (1-7)")
    ax4.set_title("Schema Fit", loc='left', fontweight='bold')
    _panel_label(ax4, "E")
    _clean_axes(ax4)

    # New Panel F: Legitimacy (Voice Check) (was C)
    ax5 = fig.add_subplot(gs[1, 2])
    d_leg = manip.get("variables", {}).get("LIT_Index", {}).get("distributions", {}).get("by_voice", {})
    raincloud(ax5, [d_leg.get("Gen", []), d_leg.get("Auth", [])], [1, 2], cols_voice)
    ax5.set_xticks([1, 2]); ax5.set_xticklabels(["Generic", "Authority"])
    ax5.set_ylabel("Index (1-7)")
    ax5.set_title("Perceived Legitimacy", loc='left', fontweight='bold')
    _panel_label(ax5, "F")
    _clean_axes(ax5)

    # --- Row 3: Main Outcomes (Old D, E, F -> New G, H, I) ---
    
    cells_rt = exp2.get("distributions", {}).get("participant_rt", {}).get("cells", {})
    cells_fraud = exp2.get("distributions", {}).get("participant_fraud", {}).get("cells", {})
    cells_freq = exp2.get("distributions", {}).get("participant_fraud_freq", {}).get("cells", {})
    
    # New Panel G: Response Time (was D)
    ax6 = fig.add_subplot(gs[2, 0])
    data_rt = [cells_rt.get(k, {}).get("mean_rt_sec", []) for k in order]
    raincloud(ax6, data_rt, [1, 2, 4, 5], cols_outcome, ymax=30)
    ax6.set_xticks([1.5, 4.5]); ax6.set_xticklabels(["Low Stress", "High Stress"])
    ax6.set_ylabel("Time (s)")
    ax6.set_title("Response Time", loc='left', fontweight='bold')
    _panel_label(ax6, "G")
    _clean_axes(ax6)

    # New Panel H: Compliance (was E)
    ax7 = fig.add_subplot(gs[2, 1])
    data_fraud = [cells_fraud.get(k, {}).get("fraud_rate", []) for k in order]
    bar_scatter(ax7, data_fraud, [1, 2, 4, 5], cols_outcome, "Compliance Rate", ymax=0.06)
    ax7.set_xticks([1.5, 4.5]); ax7.set_xticklabels(["Low Stress", "High Stress"])
    ax7.set_title("Fraud Compliance", loc='left', fontweight='bold')
    _panel_label(ax7, "H")
    _clean_axes(ax7)

    # New Panel I: Frequency (was F)
    ax8 = fig.add_subplot(gs[2, 2])
    data_freq = [cells_freq.get(k, {}).get("fraud_count", []) for k in order]
    bar_scatter(ax8, data_freq, [1, 2, 4, 5], cols_outcome, "Cumulative Count", ymax=0.4)
    ax8.set_xticks([1.5, 4.5]); ax8.set_xticklabels(["Low Stress", "High Stress"])
    ax8.set_title("Fraud Frequency", loc='left', fontweight='bold')
    _panel_label(ax8, "I")
    _clean_axes(ax8)

    # --- Legend ---
    legend_elements = [
        # Stress (Panel D, formerly A)
        Patch(facecolor=C_MOBILITY, alpha=0.6, label='Low Stress'),
        Patch(facecolor=C_RATE, alpha=0.6, label='High Stress'),
        # Voice/Group (Panels A-C, E-I)
        Patch(facecolor=C_PM, alpha=0.6, label='Standard/Friendly'),
        Patch(facecolor=C_TEMP, alpha=0.6, label='Auth/Dialect')
    ]
    
    fig.legend(handles=legend_elements, loc='lower center', 
               bbox_to_anchor=(0.5, 0.0), ncol=4, 
               frameon=False, fontsize=FONT_S)
    
    plt.subplots_adjust(bottom=0.08)
    
    plt.savefig(os.path.join(OUT_DIR, "Figure_04_Experiment.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "Figure_04_Experiment.png"))
    print(">>> Generated Figure_04_Experiment (3 Rows) with Adjusted Order.")

if __name__ == "__main__":
    create_fig4()