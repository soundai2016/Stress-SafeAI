import os
import json
import warnings
import textwrap
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import gaussian_filter1d
from scipy import stats
import matplotlib.ticker as ticker

# =============================================================================
# 1. Configuration & Styling (Standardized for all Figures)
# =============================================================================

# Dimensions
CM = 1/2.54
FIG_WIDTH_INCH = 18.0 * CM
FIG_HEIGHT_INCH = 22.0 * CM 

# High Contrast Palette (Uniformly applied)
C_RATE         = "#990000"  # Dark Red (High Stress/Unfriendly)
C_TEMP         = "#D55E00"  # Vermilion (Authority/High Assertiveness)
C_PM           = "#0072B2"  # Blue (Primary/Standard/Friendly)
C_MOBILITY     = "#009E73"  # Green
C_JOINT        = "#E69F00"  # Orange (Concrete)
C_NEUTRAL      = "#4D4D4D"  # Grey
C_BLACK        = "#000000"
C_WHITE        = "#FFFFFF"
C_DIVERGE_LOW  = "#56B4E9"  # Light Blue

# Font Sizes
FONT_S = 7   # Ticks
FONT_M = 8   # Labels
FONT_L = 9   # Titles
FONT_XL = 10 # Panel Labels

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_S,
    "axes.titlesize": FONT_L,
    "axes.labelsize": FONT_M,
    "axes.linewidth": 0.6,
    "axes.edgecolor": C_BLACK,
    "lines.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": False,
    "xtick.bottom": True,
    "ytick.left": True,
    "pdf.fonttype": 42,
    "text.color": "#222222"
})

warnings.filterwarnings("ignore")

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
    """Standardized panel label (A, B, C...)"""
    ax.text(-0.1, 1.1, label, transform=ax.transAxes, 
            fontsize=FONT_XL, fontweight="bold", va="bottom", ha="right", color=C_BLACK)

def _clean_axes(ax, show_bottom=True, show_left=True):
    """Tufte-style axes cleaning."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(show_bottom)
    ax.spines["left"].set_visible(show_left)
    ax.grid(False) 

def _format_date_short(date_str):
    try:
        dt = datetime.strptime(date_str, "%Y-%m")
        return dt.strftime("%b.%y")
    except ValueError:
        return date_str

def _add_stats_box(ax, text_str, loc='upper right'):
    """Add a standardized stats box to the axes."""
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=C_NEUTRAL, linewidth=0.5)
    ax.text(0.95 if 'right' in loc else 0.05, 
            0.95 if 'upper' in loc else 0.05, 
            text_str, transform=ax.transAxes, fontsize=FONT_S-1,
            verticalalignment='top' if 'upper' in loc else 'bottom',
            horizontalalignment='right' if 'right' in loc else 'left',
            bbox=props)

# =============================================================================
# 3. Figure 1 & 2 Modules
# =============================================================================

def _draw_missingness(ax, miss):
    ax.set_title("Data coverage (Missingness %)", loc="left", fontweight="bold")
    rows = miss.get("missing", [])
    rows = [r for r in rows if float(r.get("missing_pct", 0)) > 0]
    if not rows:
        ax.text(0.5, 0.5, "No Missing Data", ha='center')
        _clean_axes(ax)
        return
    vars_ = [r["var"] for r in rows]
    vals = [float(r["missing_pct"]) for r in rows]
    x = np.arange(len(vars_))
    bars = ax.bar(x, vals, color=C_PM, edgecolor=C_BLACK, linewidth=0.5, zorder=3)
    for bar, val in zip(bars, vals):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.1, f"{val:.1f}%", ha='center', va='bottom', fontsize=5)
    ax.set_xticks(x)
    clean_labels = [textwrap.fill(v.replace("_", " ").title().replace("Pm25", "PM2.5").replace("Aqi", "AQI"), 10) for v in vars_]
    ax.set_xticklabels(clean_labels, rotation=30, ha="right", fontsize=FONT_S-1)
    ax.set_ylabel("Missing (%)")
    _clean_axes(ax)

def _draw_stress_sensitivity(ax, sens):
    ax.set_title("Stress-index sensitivity", loc="left", fontweight="bold")
    variants = sens.get("variants", [])
    x_labels = ["Low", "Mid", "High"]
    x = np.arange(len(x_labels))
    ax.axhline(0, color=C_BLACK, linewidth=0.6)

    n_var = max(1, len(variants))
    offsets = np.linspace(-0.06, 0.06, n_var) if n_var > 1 else np.array([0.0])

    colors = [C_MOBILITY, C_PM, C_TEMP]
    for i, v in enumerate(variants):
        late = np.asarray(v.get("late_per_100k", []), dtype=float)
        lo = np.asarray(v.get("ci_low", []), dtype=float)
        hi = np.asarray(v.get("ci_high", []), dtype=float)
        if len(late) != 3 or len(lo) != 3 or len(hi) != 3:
            continue

        c = colors[i % len(colors)]
        yerr = np.vstack([late - lo, hi - late])
        ax.errorbar(
            x + offsets[i],
            late,
            yerr=yerr,
            fmt="o-",
            linewidth=1.2,
            color=c,
            markersize=3,
            capsize=2.5,
            elinewidth=1.0,
            label=v.get("variant_label", ""),
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("LATE (per 100k)")
    ax.legend(loc="lower right", frameon=False, fontsize=FONT_S-1)
    _clean_axes(ax)


def _draw_propensity(fig, gs_spec, balance):
    gs_inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_spec, hspace=0.1)
    prop = balance.get("propensity", {})
    bins = np.asarray(prop.get("hist", {}).get("bins", []), dtype=float)
    if len(bins) > 1:
        mids = (bins[:-1] + bins[1:]) / 2.0
        ht = gaussian_filter1d(np.asarray(prop["hist"]["treat"], dtype=float), 1.5)
        hc = gaussian_filter1d(np.asarray(prop["hist"]["ctrl"], dtype=float), 1.5)
        y_limit = max(ht.max(), hc.max()) * 1.15
        ax_top = fig.add_subplot(gs_inner[0])
        ax_top.fill_between(mids, 0, ht, color=C_PM, alpha=0.5, label="Z=1")
        ax_top.set_ylabel("Count", fontsize=6)
        ax_top.set_ylim(0, y_limit)
        ax_top.set_title("Propensity score overlap", loc="left", fontweight="bold")
        _clean_axes(ax_top, show_bottom=False)
        ax_top.tick_params(labelbottom=False, bottom=False)
        ax_btm = fig.add_subplot(gs_inner[1], sharex=ax_top)
        ax_btm.fill_between(mids, 0, hc, color=C_NEUTRAL, alpha=0.4, label="Z=0")
        ax_btm.set_ylim(y_limit, 0)
        ax_btm.set_xlabel("P(Z=1|X)")
        _clean_axes(ax_btm, show_bottom=True)
        ax_btm.spines['top'].set_visible(True)
    else:
        ax = fig.add_subplot(gs_spec); ax.text(0.5,0.5, "No Data"); ax.axis('off')

def _draw_ri(ax, ri, placebo=None):
    ax.set_title("Rand. Inference (ITT$_Y$)", loc="left", fontweight="bold")
    test = ri.get("tests", {}).get("ITT_Y_victim_per_100k", {}) if isinstance(ri, dict) else {}
    counts = np.asarray(test.get("hist", {}).get("counts", []), dtype=float)
    edges = np.asarray(test.get("hist", {}).get("edges", []), dtype=float)
    if len(counts) == 0 or len(edges) == 0:
        _clean_axes(ax)
        return

    mids = (edges[:-1] + edges[1:]) / 2.0
    ax.bar(mids, counts, width=np.diff(edges), color=C_PM, alpha=0.3, zorder=2)

    ax.axvline(0, color=C_BLACK, linestyle="--", linewidth=0.8, zorder=3)
    obs = float(test.get("observed", 0.0))
    ax.axvline(obs, color=C_TEMP, linewidth=1.5, zorder=4)

    p = test.get("p_value", None)
    if p is not None and np.isfinite(p):
        ax.text(0.02, 0.92, f"p={float(p):.4f}", transform=ax.transAxes, fontsize=FONT_S)

    ax.set_xlabel("Risk Difference (per 100,000 call tasks)", fontsize=FONT_S)
    ax.set_ylabel("Permutation count", fontsize=FONT_S)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))

    _clean_axes(ax)


def _draw_time_share(ax, assign):
    ax.set_title("Assignment share over time", loc="left", fontweight="bold")
    ym = assign.get("year_month", [])
    share = np.asarray(assign.get("share_Z1", []), dtype=float)
    if len(ym) > 0:
        x = np.arange(len(ym))
        ax.plot(x, share, color=C_PM, linewidth=1.2, marker="o", markersize=2)
        ax.set_ylim(0, 1.0)
        ax.set_xticks(x[::max(1, len(x)//6)])
        ax.set_xticklabels([_format_date_short(ym[i]) for i in range(0, len(ym), max(1, len(x)//6))], fontsize=6)
    _clean_axes(ax)

def _draw_time_itt(ax, eff):
    ax.set_title("ITT stability over time", loc="left", fontweight="bold")
    mon = eff.get("monthly", {})
    ym2 = mon.get("year_month", [])
    rd = np.asarray(mon.get("itt_per_100k", []), dtype=float)
    if len(ym2) > 0:
        x = np.arange(len(ym2))
        ax.axhline(0, color=C_BLACK, linewidth=0.6)
        ax.plot(x, rd, color=C_MOBILITY, linewidth=1.2, marker="o", markersize=2)
        ax.set_xticks(x[::max(1, len(x)//6)])
        ax.set_xticklabels([_format_date_short(ym2[i]) for i in range(0, len(ym2), max(1, len(x)//6))], fontsize=6)
    _clean_axes(ax)

def _draw_het_forest(ax, payload, title):
    groups = payload.get("groups", [])
    rd = np.asarray(payload.get("late_per_100k", []), dtype=float)
    lo, hi = np.asarray(payload.get("ci_low", []), dtype=float), np.asarray(payload.get("ci_high", []), dtype=float)
    if not groups: return
    y_pos = np.arange(len(groups))
    ax.errorbar(rd, y_pos, xerr=[rd-lo, hi-rd], fmt='none', ecolor=C_MOBILITY, elinewidth=1.5, capsize=2)
    ax.scatter(rd, y_pos, color=C_TEMP, s=15, zorder=3, marker='s')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(groups, fontsize=6)
    ax.invert_yaxis()

    ax.set_title(title, loc="left", fontweight="bold")
    _clean_axes(ax)

def _draw_het_bar(ax, payload, title, color):
    groups = payload.get("groups", [])
    rd = np.asarray(payload.get("late_per_100k", []), dtype=float)
    lo, hi = np.asarray(payload.get("ci_low", []), dtype=float), np.asarray(payload.get("ci_high", []), dtype=float)
    if not groups: return
    y_pos = np.arange(len(groups))
    ax.barh(y_pos, rd, xerr=[rd-lo, hi-rd], color=color, alpha=0.8, height=0.6, capsize=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(groups, fontsize=6)
    ax.invert_yaxis()

    ax.set_title(title, loc="left", fontweight="bold")
    _clean_axes(ax)

# =============================================================================
# 4. Refined Figure 3 Modules (Aligned and Spaced)
# =============================================================================

def _draw_interaction(ax, data):
    """Refined Interaction Plot with clear legend and colors."""
    means = data.get('means', {})
    if not means: return
    x = [0, 1]
    ax.plot(x, [means.get('pt_friendly', 0), means.get('hn_friendly', 0)], 
            'o-', label='Friendly Tone', color=C_PM, linewidth=1.2, markersize=5)
    ax.plot(x, [means.get('pt_unfriendly', 0), means.get('hn_unfriendly', 0)], 
            's--', label='Unfriendly Tone', color=C_RATE, linewidth=1.2, markersize=5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Mandarin', 'Henan Dialect'], fontsize=FONT_S)
    ax.set_ylabel("Psychological Fit", fontsize=FONT_M)
    ax.set_title("Tone $\\times$ Dialect Interaction", loc='left', fontweight='bold', fontsize=FONT_L)
    ax.legend(fontsize=FONT_S-1, frameon=False, loc='best')
    _clean_axes(ax)

def _draw_bar_fig3(ax, data, ylabel, title, colors, rots=0):
    """Standardized Bar Chart for Exp Results with Significance Brackets."""
    if not data: return
    means = [data.get('mean_1', 0), data.get('mean_2', 0)]
    cis = [1.96 * data.get('se_1', 0), 1.96 * data.get('se_2', 0)]
    x = np.arange(2)
    ax.bar(x, means, yerr=cis, color=colors, alpha=0.85, capsize=3, 
           edgecolor=C_BLACK, linewidth=0.6, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([data.get('label_1', ''), data.get('label_2', '')], 
                       rotation=rots, fontsize=FONT_S)
    ax.set_ylabel(ylabel, fontsize=FONT_M)
    ax.set_title(title, loc='left', fontweight='bold', fontsize=FONT_L)
    p = data.get('p_val', 1.0)
    sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
    y_max = max([m + c for m, c in zip(means, cis)])
    h_line = y_max * 1.1
    ax.plot([0, 0, 1, 1], [h_line, h_line*1.02, h_line*1.02, h_line], color=C_BLACK, lw=0.6)
    ax.text(0.5, h_line*1.03, sig, ha='center', va='bottom', fontsize=FONT_S, fontweight='bold')
    ax.set_ylim(0, h_line * 1.25)
    _clean_axes(ax)

# =============================================================================
# 5. Audio Quality Validation (Refined Module)
# =============================================================================

def _draw_audio_dist(ax, data, column, title, color, xlabel, stats_text,loc='upper right'):
    """Distribution plot for audio quality metrics with embedded stats."""
    # Histogram with KDE-like smooth curve
    n, bins, patches = ax.hist(data[column], bins=25, density=True, color=color, alpha=0.4, edgecolor=color, linewidth=0.5)
    
    # Simple KDE estimation for visual smoothness
    if len(data[column]) > 1:
        kde = stats.gaussian_kde(data[column])
        x_range = np.linspace(bins[0], bins[-1], 200)
        ax.plot(x_range, kde(x_range), color=color, linewidth=1.5)
    
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    
    # Add stats box
    _add_stats_box(ax, stats_text, loc)
    _clean_axes(ax)

def _draw_audio_scatter(ax, df):
    """Scatter plot of SNR vs Duration to show relationship."""
    
    ax.scatter(df['duration_sec'], df['snr'], alpha=0.4, s=6, 
               color=C_PM, edgecolors='none', rasterized=True)

    if len(df) > 1:
        slope, intercept, r_value, p_value, std_err = stats.linregress(df['duration_sec'], df['snr'])
        x_vals = np.array([df['duration_sec'].min(), df['duration_sec'].max()])
        ax.plot(x_vals, intercept + slope * x_vals, color=C_RATE, linestyle='--', linewidth=1.0, label='Trend')

    ax.set_title("Duration vs. SNR Relationship", loc="left", fontweight="bold")
    ax.set_xlabel("Duration (s)")
    ax.set_ylabel("SNR (dB)")
    
    # Calculate additional metrics for the box
    clipping_mean = df['clipping_ratio'].mean() * 100
    completed_pct = df['completed'].mean() * 100
    valid_count = len(df[df['valid']==True])
    
    stats_text = (f"N (Valid): {valid_count}\n"
                #   f"Completed: {completed_pct:.1f}%\n"
                  f"Avg Clipping: {clipping_mean:.3f}%\n"
                  f"Corr (r): {r_value:.2f}")
    
    _add_stats_box(ax, stats_text, loc='upper left')
    _clean_axes(ax)

# =============================================================================
# 6. Figure Generators
# =============================================================================

def create_ext_fig1_validity(res_dir, out_dir):
    miss, bal, ri, sens, plc = _load(f"{res_dir}/plot_ext_missingness.json"), _load(f"{res_dir}/plot_ext_balance.json"), \
                               _load(f"{res_dir}/plot_ext_randomization_inference.json"), _load(f"{res_dir}/plot_ext_stress_sensitivity.json"), \
                               _load(f"{res_dir}/plot_ext_placebo.json")
    fig = plt.figure(figsize=(FIG_WIDTH_INCH, FIG_HEIGHT_INCH * 0.7))
    gs = gridspec.GridSpec(2, 2, wspace=0.3, hspace=0.4)
    ax_a = fig.add_subplot(gs[0,0]); _panel_label(ax_a, "A"); _draw_missingness(ax_a, miss)
    _panel_label(fig.add_subplot(gs[0,1], frameon=False, xticks=[], yticks=[]), "B"); _draw_propensity(fig, gs[0,1], bal)
    ax_c = fig.add_subplot(gs[1,0]); _panel_label(ax_c, "C"); _draw_stress_sensitivity(ax_c, sens)
    ax_d = fig.add_subplot(gs[1,1]); _panel_label(ax_d, "D"); _draw_ri(ax_d, ri, plc)
    plt.savefig(f"{out_dir}/Extended_Data_Fig1.pdf")
    plt.savefig(f"{out_dir}/Extended_Data_Fig1.png", dpi=600)    

def create_ext_fig2_heterogeneity(res_dir, out_dir):
    het, asg, eff = _load(f"{res_dir}/plot_ext_heterogeneity.json"), _load(f"{res_dir}/plot_ext_assignment_over_time.json"), \
                    _load(f"{res_dir}/plot_ext_effect_over_time.json")
    fig = plt.figure(figsize=(FIG_WIDTH_INCH, FIG_HEIGHT_INCH))
    gs = gridspec.GridSpec(3, 2, height_ratios=[0.8, 1, 1], wspace=0.3, hspace=0.45)
    ax_a = fig.add_subplot(gs[0,0]); _panel_label(ax_a, "A"); _draw_time_share(ax_a, asg)
    ax_b = fig.add_subplot(gs[0,1]); _panel_label(ax_b, "B"); _draw_time_itt(ax_b, eff)
    ax_c = fig.add_subplot(gs[1,0]); _panel_label(ax_c, "C"); _draw_het_bar(ax_c, het.get("gender", {}), "Effect by Gender", C_MOBILITY)
    ax_d = fig.add_subplot(gs[1,1]); _panel_label(ax_d, "D"); _draw_het_forest(ax_d, het.get("age", {}), "Effect by Age Group")
    ax_e = fig.add_subplot(gs[2,0]); _panel_label(ax_e, "E"); _draw_het_forest(ax_e, het.get("time_cat", {}), "Effect by Time of Day")
    ax_f = fig.add_subplot(gs[2,1]); _panel_label(ax_f, "F"); _draw_het_forest(ax_f, het.get("day_type", {}), "Effect by Day Type")
    plt.savefig(f"{out_dir}/Extended_Data_Fig2.pdf")
    plt.savefig(f"{out_dir}/Extended_Data_Fig2.png", dpi=600)

def create_ext_fig3_exp1(res_dir, out_dir):
    data = _load(f"{res_dir}/experiment_results.json")
    d1, d2 = data.get('experiment_a', {}), data.get('experiment_b', {})
    fig = plt.figure(figsize=(FIG_WIDTH_INCH, FIG_WIDTH_INCH * 0.8)) 
    gs = gridspec.GridSpec(2, 2, wspace=0.35, hspace=0.5)
    ax_a = fig.add_subplot(gs[0, 0]); _panel_label(ax_a, "A"); _draw_interaction(ax_a, d1.get('panel_c', {}))
    ax_b = fig.add_subplot(gs[0, 1]); _panel_label(ax_b, "B"); _draw_bar_fig3(ax_b, d2.get('panel_a'), 'Schema Fit', 'Concreteness', [C_PM, C_JOINT])
    ax_c = fig.add_subplot(gs[1, 0]); _panel_label(ax_c, "C"); _draw_bar_fig3(ax_c, d2.get('panel_b'), 'Willingness to Help', 'Concreteness (Willing)', [C_PM, C_JOINT])
    ax_d = fig.add_subplot(gs[1, 1]); _panel_label(ax_d, "D"); _draw_bar_fig3(ax_d, d2.get('panel_d'), 'Willingness to Help', 'Assertiveness (Willing)', [C_PM, C_TEMP])
    plt.savefig(f"{out_dir}/Extended_Data_Fig3.pdf")
    plt.savefig(f"{out_dir}/Extended_Data_Fig3.png", dpi=600)

def create_ext_fig4_audio_quality(res_dir, out_dir):
    """Generate Extended Data Figure 4: Audio Quality Validation with 3 Panels."""
    csv_path = f"{res_dir}/audio_quality_analysis_validated.csv"
    if not os.path.exists(csv_path):
        print(f"[WARN] Audio quality file not found: {csv_path}")
        return
    df = pd.read_csv(csv_path).dropna(subset=['snr', 'duration_sec'])

    # Filter for valid data mostly
    df_valid = df[df['valid'] == True]

    fig = plt.figure(figsize=(FIG_WIDTH_INCH, FIG_WIDTH_INCH * 0.35))
    gs = gridspec.GridSpec(1, 3, wspace=0.35, top=0.82, bottom=0.22)
    
    # Panel A: SNR Distribution
    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "A")
    snr_mean = df_valid['snr'].mean()
    snr_std = df_valid['snr'].std()
    snr_stats = f"Mean: {snr_mean:.2f} dB\nStd: {snr_std:.2f}"
    _draw_audio_dist(ax_a, df_valid, 'snr', "Signal-to-Noise Ratio", C_PM, "SNR (dB)", snr_stats, loc='upper left')
    
    # Panel B: Duration Distribution
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "B")
    dur_mean = df_valid['duration_sec'].mean()
    dur_median = df_valid['duration_sec'].median()
    dur_stats = f"Mean: {dur_mean:.1f} s\nMedian: {dur_median:.1f} s"
    _draw_audio_dist(ax_b, df_valid, 'duration_sec', "Recording Duration", C_MOBILITY, "Duration (s)", dur_stats, loc='upper right')
    
    # Panel C: Duration vs SNR Scatter (replaces Table)
    ax_c = fig.add_subplot(gs[0, 2])
    _panel_label(ax_c, "C")
    _draw_audio_scatter(ax_c, df_valid)
    
    plt.savefig(f"{out_dir}/Extended_Data_Fig4.pdf")
    plt.savefig(f"{out_dir}/Extended_Data_Fig4.png", dpi=600)

# =============================================================================
# 7. Main Execution
# =============================================================================

if __name__ == "__main__":
    RES_DIR, FIG_DIR = "result", "figures"
    if not os.path.exists(FIG_DIR): os.makedirs(FIG_DIR)

    # Export all figures with consistent styling
    create_ext_fig1_validity(RES_DIR, FIG_DIR)
    create_ext_fig2_heterogeneity(RES_DIR, FIG_DIR)
    create_ext_fig3_exp1(RES_DIR, FIG_DIR)
    
    # New audio validation figure (Fig S4)
    create_ext_fig4_audio_quality(RES_DIR, FIG_DIR)

    print(f"[Success] All Figures exported to: {FIG_DIR}")