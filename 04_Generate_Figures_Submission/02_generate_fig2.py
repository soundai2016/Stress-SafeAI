import numpy as np
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata

# =============================================================================
# 1. Configuration
# =============================================================================

CM = 1/2.54
FIG_WIDTH_INCH = 18.0 * CM
FIG_HEIGHT_INCH = 22.0 * CM 

# High Contrast Palette 
C_RATE         = "#990000" 
C_TEMP         = "#D55E00" 
C_PM           = "#0072B2" 
C_MOBILITY     = "#009E73" 
C_JOINT        = "#E69F00" 
C_WHITE        = "#FFFFFF"

# Font Settings
FONT_S = 7
FONT_M = 8
FONT_L = 9
FONT_XL = 10

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_S,
    "axes.labelsize": FONT_M,
    "axes.titlesize": FONT_L,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "figure.dpi": 600,
    "text.color": "#222222"
})

# =============================================================================
# 2. Helpers
# =============================================================================

def _load_json(filename):
    paths = [filename, os.path.join("result", filename)]
    for p in paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    print(f"Warning: {filename} not found.")
    return {}

def _clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis='both', width=0.6, length=2.5, pad=2)

def _add_panel_label(ax, label):
    ax.text(-0.15, 1.05, label, transform=ax.transAxes, 
            fontsize=FONT_XL, fontweight="bold", color="black", va='bottom', ha='right')

def _get_diverging_cmap():
    # Blue (Low) -> White -> Red (High)
    colors = [(0.0, C_PM), (0.5, C_WHITE), (1.0, C_TEMP)]
    return LinearSegmentedColormap.from_list("science_div", colors, N=256)

# =============================================================================
# 3. Plotting Functions
# =============================================================================

def plot_trend_split(fig, grid_cell, data, color_top, color_bottom, title, label, 
                     secondary_col=None, sec_label=""):
    gs_inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=grid_cell, 
                                                height_ratios=[1, 0.8], hspace=0.1)
    
    ax_top = fig.add_subplot(gs_inner[0])
    ax_bot = fig.add_subplot(gs_inner[1], sharex=ax_top)
    
    _clean_axes(ax_top)
    _clean_axes(ax_bot)
    _add_panel_label(ax_top, label)
    ax_top.set_title(title, fontsize=FONT_L, fontweight="bold", pad=4)

    if not data or "year_month" not in data:
        ax_top.axis("off"); ax_bot.axis("off")
        return

    raw_dates = data["year_month"]
    formatted_dates = [pd.to_datetime(d).strftime('%y-%b') for d in raw_dates]
    x = np.arange(len(formatted_dates))
    rate = np.array(data.get("rate_per_100k_records", []))
    
    # --- Top: Rate (High Contrast Black/Grey) ---
    if "ci_low" in data and "ci_high" in data:
        ax_top.fill_between(x, data["ci_low"], data["ci_high"], color=color_top, alpha=0.15, lw=0)
    ax_top.plot(x, rate, color=color_top, marker="o", ms=2.0, lw=1.0)
    ax_top.set_ylabel("Rate/100k", color=color_top)
    
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(bottom=False)

    # --- Bottom: Exposure (Colored) ---
    if secondary_col and secondary_col in data:
        sec_data = data[secondary_col]
        ax_bot.plot(x, sec_data, color=color_bottom, ls="-", lw=1.0)
        ax_bot.fill_between(x, sec_data, min(sec_data), color=color_bottom, alpha=0.1)
        ax_bot.set_ylabel(sec_label, fontsize=FONT_S, color=color_bottom)
    
    step = max(1, len(x) // 6)
    ax_bot.set_xticks(x[::step])
    ax_bot.set_xticklabels([formatted_dates[i] for i in range(0, len(x), step)], rotation=30, ha='right')

def plot_curve(ax, data, color, xlabel, title, label):
    _clean_axes(ax)
    _add_panel_label(ax, label)
    ax.set_title(title, fontsize=FONT_L, fontweight="bold", pad=6)

    if not data or "grid" not in data: 
        ax.axis("off"); return
    
    grid = np.array(data["grid"])
    rd = np.array(data["rd_per_100k"])
    
    ax.axhline(0, color="black", lw=0.6, alpha=0.3, linestyle=":")
    if "rd_ci_low" in data and "rd_ci_high" in data:
        ax.fill_between(grid, data["rd_ci_low"], data["rd_ci_high"], color=color, alpha=0.15, lw=0)
    
    ax.plot(grid, rd, color=color, lw=1.2)
    idx = np.argmax(rd)
    ax.plot(grid[idx], rd[idx], "o", color=color, ms=3)
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Risk/100k")

def plot_bar_groups(ax, data, color, title, label):
    _clean_axes(ax)
    _add_panel_label(ax, label)
    ax.set_title(title, fontsize=FONT_L, fontweight="bold", pad=6)

    if not data or "groups" not in data: 
        ax.axis("off"); return
    
    grps = data["groups"]
    vals = np.array(data.get("rate_per_100k_records", data.get("rd_per_100k", [])))
    lo = np.array(data.get("ci_low", data.get("rd_ci_low", vals)))
    hi = np.array(data.get("ci_high", data.get("rd_ci_high", vals)))
    
    x = np.arange(len(grps))
    yerr = [vals-lo, hi-vals]
    ax.bar(x, vals, yerr=yerr, color=color, alpha=0.7, capsize=3, width=0.6, edgecolor=color)
    
    ax.set_xticks(x)
    ax.set_xticklabels(grps, rotation=15, ha='right')
    ax.set_ylabel("Rate/100k")

def plot_triple_strata(fig, grid_cell, data, label):
    gs_inner = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=grid_cell, 
                                                height_ratios=[1, 1, 1, 0.15], 
                                                hspace=0.35) 
    
    if not data or "strata" not in data:
        ax = fig.add_subplot(gs_inner[0])
        ax.text(0.5, 0.5, "Data Not Available", ha='center')
        ax.axis("off")
        return

    strata = data["strata"]
    order = ["High Crowding", "Mid Crowding", "Low Crowding"] 
    available_keys = list(strata.keys())
    sorted_keys = []
    for o in order:
        for k in available_keys:
            if o in k: sorted_keys.append(k)
    if not sorted_keys: sorted_keys = available_keys[:3]

    cmap = _get_diverging_cmap()
    
    all_vals = []
    for k in sorted_keys:
        if k in strata:
            m = np.array(strata[k]["matrix"])
            all_vals.extend(m[~np.isnan(m)].flatten())
    
    vmax = np.percentile(np.abs(all_vals), 99) if all_vals else 1
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    
    cf = None 

    for i, key in enumerate(sorted_keys):
        ax = fig.add_subplot(gs_inner[i])
        _clean_axes(ax)
        
        if i == 0:
            _add_panel_label(ax, label)
            ax.set_title("Triple Joint Impact", fontsize=FONT_L, fontweight="bold", pad=8)
        
        ax.text(0.03, 0.85, key, transform=ax.transAxes, 
                fontsize=FONT_S, fontweight="bold", color="#333333", 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1.5))

        if key in strata:
            s_data = strata[key]
            z = np.array(s_data["matrix"])
            tx = np.array(s_data["temp_grid"])
            py = np.array(s_data["pm_grid"])
            
            gx, gy = np.mgrid[tx.min():tx.max():100j, py.min():py.max():100j]
            tg, pg = np.meshgrid(tx, py)
            
            mask = ~np.isnan(z)
            if np.any(mask):
                try:
                    gz = griddata((tg[mask], pg[mask]), z[mask], (gx, gy), method='cubic')
                    cf = ax.contourf(gx, gy, gz, levels=20, cmap=cmap, norm=norm, extend="both")
                except:
                    pass
        
        ax.set_ylabel(r"PM$_{2.5}$", fontsize=FONT_S)
        
        if i == len(sorted_keys) - 1:
            ax.set_xlabel("Temp (°C)", fontsize=FONT_S)
        else:
            ax.set_xticklabels([])
            ax.tick_params(bottom=False)

    if cf:
        cbar_ax = fig.add_subplot(gs_inner[3])
        cbar = plt.colorbar(cf, cax=cbar_ax, orientation="horizontal")
        cbar.set_label("Excess Risk / 100k", size=FONT_S)
        cbar.locator = ticker.MaxNLocator(nbins=6)
        cbar.update_ticks()
        cbar.ax.tick_params(labelsize=FONT_S)

# =============================================================================
# 4. Main Export
# =============================================================================

def create_fig2_final():
    # Load Data
    temp = _load_json("plot_temperature_data.json")
    pol  = _load_json("plot_pollution_data.json")
    joint= _load_json("plot_joint_exposure_data.json")
    mob  = _load_json("plot_mobility_data.json")
    triple = _load_json("plot_triple_exposure_data.json")

    fig = plt.figure(figsize=(FIG_WIDTH_INCH, FIG_HEIGHT_INCH), dpi=600)
    
    # 3x3 Grid
    gs = gridspec.GridSpec(3, 3, height_ratios=[1, 1, 1], width_ratios=[1, 1, 1],
                           hspace=0.45, wspace=0.35, left=0.08, right=0.98, top=0.95, bottom=0.08)

    # --- ROW 1 ---
    # A & B (Temp)
    plot_trend_split(fig, gs[0, 0], temp.get("panel_a", {}).get("monthly"), 
                     C_RATE, C_TEMP, "Temperature Trend", "A", "temp_mean", "T(°C)")

    ax_b = fig.add_subplot(gs[0, 1])
    plot_curve(ax_b, temp.get("panel_b", {}).get("curve"), C_TEMP, "Temperature (°C)", "Temp Risk", "B")
    
    # G (Subgroup) 
    ax_g = fig.add_subplot(gs[0, 2])
    plot_bar_groups(ax_g, joint.get("panel_b"), C_JOINT, "Subgroup Analysis", "G")

    # --- ROW 2 ---
    # C & D (PM)
    plot_trend_split(fig, gs[1, 0], pol.get("panel_a", {}).get("monthly"), 
                     C_RATE, C_PM, "PM2.5 Trend", "C", "pollution_mean", "PM")

    ax_d = fig.add_subplot(gs[1, 1])
    plot_curve(ax_d, pol.get("panel_b", {}).get("curve"), C_PM, r"PM$_{2.5}$", "PM2.5 Risk", "D")

    # --- ROW 3 ---
    # E & F (Mobility)
    plot_trend_split(fig, gs[2, 0], mob.get("panel_a", {}).get("monthly"), 
                     C_RATE, C_MOBILITY, "Mobility Trend", "E", "mobility_mean", "Mobility")

    ax_f = fig.add_subplot(gs[2, 1])
    plot_curve(ax_f, mob.get("panel_b", {}).get("curve"), C_MOBILITY, "Crowding Ratio", "Mobility Risk", "F")

    # --- SPANNING COLUMN (H) ---
    plot_triple_strata(fig, gs[1:3, 2], triple, "H")

    # Save
    out_dir = "figures"
    if not os.path.exists(out_dir): os.makedirs(out_dir)
    out_name = os.path.join(out_dir, "Figure_02_Field")
    
    plt.savefig(f"{out_name}.pdf", format='pdf')
    plt.savefig(f"{out_name}.png", dpi=600)
    print(f"Figure generated: {out_name}.png")

if __name__ == "__main__":
    create_fig2_final()