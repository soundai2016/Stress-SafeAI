import numpy as np
import os
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.path as mpath
import matplotlib.patheffects as path_effects
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter1d

# =============================================================================
# 1. Configuration (Science Standard)
# =============================================================================

CM = 1/2.54
FIG_WIDTH_INCH = 18.0 * CM
FIG_HEIGHT_INCH = 22.0 * CM 

# Color Palette
C_PRIMARY      = "#0072B2" # Blue
C_CONTRAST     = "#D55E00" # Red
C_ACCENT       = "#009E73" # Teal
C_NEUTRAL      = "#4D4D4D" # Dark Grey
C_SUBTLE       = "#F0F0F0" # Light Grey
C_WHITE        = "#FFFFFF"
C_TEXT         = "#222222"
C_BG_TEAL_DARK = "#E0F2F1"

# Plot Settings
FONT_S = 7   # Tick labels
FONT_M = 8   # Axis labels
FONT_L = 9   # Subplot titles
FONT_XL = 10 # Panel labels

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_S,
    "axes.labelsize": FONT_M,
    "axes.titlesize": FONT_L,
    "xtick.labelsize": FONT_S,
    "ytick.labelsize": FONT_S,
    "legend.fontsize": FONT_S,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": C_TEXT,
    "figure.dpi": 600
})

PALETTE = {
    'red': C_CONTRAST, 'teal': C_ACCENT, 'blue': C_PRIMARY,
    'cyan': "#56B4E9", 'amber': "#E69F00", 'dark': C_NEUTRAL,
    'grey': C_NEUTRAL, 'light_grey': C_SUBTLE, 'purple': "#CC79A7"
}

# =============================================================================
# 2. Helpers
# =============================================================================

def _load_json(filename):
    paths = [filename, os.path.join("result", filename)]
    for p in paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    print(f"Warning: {filename} not found. Plot area will be empty.")
    return {}

def _clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis='both', which='major', length=2.5, width=0.6, pad=2)

def _add_panel_label(ax, label):
    ax.text(-0.08, 1.02, label, transform=ax.transAxes, 
            fontsize=FONT_XL, fontweight="bold", color="black", va='bottom', ha='right')

def _add_chart_title(ax, title):
    ax.set_title(title, fontsize=FONT_M, fontweight="bold", pad=6, color=C_TEXT)

def get_halo(lw=2.0, color=C_WHITE):
    return [path_effects.withStroke(linewidth=lw, foreground=color, alpha=1.0)]

# =============================================================================
# 3. Icon Drawing Functions
# =============================================================================

def draw_icon_waveform_search(ax, x, y, size, color):
    w, h = size*0.8, size*0.4
    ax.add_patch(patches.FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.02", fc=C_WHITE, ec=color, lw=0.6, zorder=1))
    t = np.linspace(0, 1, 20)
    wave = 0.3*h*np.sin(6*np.pi*t) * np.exp(-3*(t-0.5)**2)
    ax.plot(x-w/2 + t*w, y + wave, color=color, lw=0.8, zorder=2)
    d = 0.015
    # Brackets
    ax.plot([x-w/2-d, x-w/2+0.04], [y+h/2+d, y+h/2+d], color=PALETTE['red'], lw=0.8) 
    ax.plot([x-w/2-d, x-w/2-d], [y+h/2+d, y+h/2-0.04], color=PALETTE['red'], lw=0.8)
    ax.plot([x+w/2+d, x+w/2-0.04], [y-h/2-d, y-h/2-d], color=PALETTE['red'], lw=0.8)
    ax.plot([x+w/2+d, x+w/2+d], [y-h/2-d, y-h/2+0.04], color=PALETTE['red'], lw=0.8)

def draw_icon_neural_net(ax, x, y, size, color):
    ax.add_patch(patches.Circle((x, y), size*0.12, fc=C_WHITE, ec=color, lw=0.8, zorder=3))
    offsets = [(-0.25, 0.15), (0.25, 0.15), (0, -0.25)]
    for dx, dy in offsets:
        nx, ny = x + dx*size, y + dy*size
        ax.add_patch(patches.Circle((nx, ny), size*0.08, fc=color, ec="none", zorder=2))
        ax.plot([x, nx], [y, ny], color=color, lw=0.6, zorder=1)

def draw_icon_voice_interaction(ax, x, y, size, color):
    # Bubble 1 (Left)
    b1_x, b1_y = x - 0.15*size, y + 0.1*size
    b1_w, b1_h = size*0.4, size*0.3
    ax.add_patch(patches.FancyBboxPatch((b1_x-b1_w/2, b1_y-b1_h/2), b1_w, b1_h, boxstyle="round,pad=0", fc=C_WHITE, ec=color, lw=0.6, zorder=2))
    ax.plot([b1_x-0.1*size, b1_x+0.1*size], [b1_y, b1_y], color=color, lw=0.8, zorder=3)
    
    # Bubble 2 (Right)
    b2_x, b2_y = x + 0.15*size, y - 0.1*size
    b2_w, b2_h = size*0.4, size*0.3 
    ax.add_patch(patches.FancyBboxPatch((b2_x-b2_w/2, b2_y-b2_h/2), b2_w, b2_h, boxstyle="round,pad=0", fc=color, ec="none", zorder=1))
    ax.scatter([b2_x-0.08*size, b2_x, b2_x+0.08*size], [b2_y, b2_y, b2_y], s=1.5, c=C_WHITE, zorder=3)

def draw_icon_chart_v2(ax, x, y, size, color):
    ax.plot([x-0.25*size, x-0.25*size, x+0.25*size], [y+0.2*size, y-0.2*size, y-0.2*size], color=color, lw=0.8, zorder=1)
    ax.add_patch(patches.Rectangle((x-0.15*size, y-0.19*size), 0.08*size, 0.2*size, fc=color, alpha=0.7))
    ax.add_patch(patches.Rectangle((x, y-0.19*size), 0.08*size, 0.35*size, fc=color, alpha=0.9))
    ax.add_patch(patches.Rectangle((x+0.15*size, y-0.19*size), 0.08*size, 0.15*size, fc=color, alpha=0.5))

def draw_icon_sound_wave(ax, x, y, size, color):
    ax.plot([x-0.2*size, x-0.2*size], [y-0.1*size, y+0.1*size], color=color, lw=1.0)
    verts = [(x-0.2*size, y+0.1*size), (x-0.2*size, y-0.1*size), (x, y-0.25*size), (x, y+0.25*size)]
    path = mpath.Path(verts, [mpath.Path.MOVETO, mpath.Path.LINETO, mpath.Path.LINETO, mpath.Path.LINETO])
    ax.add_patch(patches.PathPatch(path, fc="none", ec=color, lw=1.0))
    for r in [0.15, 0.25, 0.35]:
        arc = patches.Arc((x, y), size*r*2, size*r*2, theta1=-45, theta2=45, color=color, lw=0.8)
        ax.add_patch(arc)

def draw_icon_clock(ax, x, y, size, color):
    ax.scatter([x], [y], s=(size*140)**2, facecolors=C_WHITE, edgecolors=color, linewidth=0.8, zorder=2)
    ax.plot([x, x], [y, y+0.25*size], color=color, lw=0.8)
    ax.plot([x, x+0.15*size], [y, y], color=color, lw=0.8)

def draw_icon_funnel_academic(ax, x, y, size, color):
    # Professional 3D-like funnel
    top_w = size * 1.6
    bot_w = size * 0.6
    h = size * 1.2
    
    # Body (Trapezoid)
    body_verts = [
        (x - top_w/2, y + h/2),
        (x + top_w/2, y + h/2),
        (x + bot_w/2, y - h/2),
        (x - bot_w/2, y - h/2),
        (x - top_w/2, y + h/2),
    ]
    path = mpath.Path(body_verts, [mpath.Path.MOVETO, mpath.Path.LINETO, mpath.Path.LINETO, mpath.Path.LINETO, mpath.Path.CLOSEPOLY])
    ax.add_patch(patches.PathPatch(path, fc=C_SUBTLE, ec=color, lw=1.0, alpha=0.9, zorder=1))
    
    # Top Rim (Ellipse)
    ax.add_patch(patches.Ellipse((x, y + h/2), top_w, size*0.3, fc=C_WHITE, ec=color, lw=1.0, zorder=2))
    
    # Bottom Rim (Ellipse - half visible)
    ax.add_patch(patches.Arc((x, y - h/2), bot_w, size*0.15, theta1=180, theta2=360, color=color, lw=1.0, zorder=2))

    # Inner Filter Element
    ax.add_patch(patches.Rectangle((x - size*0.15, y - size*0.2), size*0.3, size*0.1, fc=PALETTE['red'], alpha=0.8, zorder=3))

    # Text inside
    ax.text(x, y + size*0.2, "Cognitive\nFilter", ha="center", va="center", fontsize=FONT_S,
            color=PALETTE['dark'], fontweight="bold", path_effects=get_halo())

def draw_stressors(ax, x, y, size, color, type_i):
    if type_i == 0: # Sun
        ax.add_patch(patches.Circle((x, y), size*0.3, fc=C_WHITE, ec=color, lw=0.6))
        for i in range(0, 360, 45):
            rad = np.radians(i)
            ax.plot([x+size*0.3*np.cos(rad), x+size*0.5*np.cos(rad)],
                    [y+size*0.3*np.sin(rad), y+size*0.5*np.sin(rad)], color=color, lw=0.8)
    elif type_i == 1: # Snow
        for i in range(0, 360, 60):
            rad = np.radians(i)
            ax.plot([x, x+size*0.5*np.cos(rad)], [y, y+size*0.5*np.sin(rad)], color=color, lw=0.8)
    elif type_i == 2: # PM2.5
        ax.add_patch(patches.Circle((x, y), size*0.4, fc=C_WHITE, ec=color, lw=0.6))
        ax.text(x, y, "PM", ha="center", va="center", fontsize=FONT_S-2, color=color, fontweight="bold")
    elif type_i == 3: # Crowd
        for off in [-0.2, 0, 0.2]:
             ax.add_patch(patches.Circle((x+off*size, y+0.1*size), size*0.1, fc=color))
             ax.add_patch(patches.Wedge((x+off*size, y-0.15*size), size*0.18, 0, 180, fc=color))

# =============================================================================
# 4. Main Plot
# =============================================================================

def create_fig1():
    fig = plt.figure(figsize=(FIG_WIDTH_INCH, FIG_HEIGHT_INCH), dpi=600)
    
    # Global Layout
    outer_gs = gridspec.GridSpec(1, 2, width_ratios=[0.38, 0.62], wspace=0.18, left=0.06, right=0.98, top=0.96, bottom=0.04)
    
    # Left Column: A, H, I
    left_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer_gs[0], hspace=0.25, height_ratios=[1.35, 0.8, 1.35])
    
    # Right Column: B, C, D-G
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer_gs[1], height_ratios=[0.35, 0.65], hspace=0.25)
    
    # Panel B gets slightly more width
    rt_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=right_gs[0], width_ratios=[1.05, 0.95], wspace=0.25)
    rb_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=right_gs[1], hspace=0.35, wspace=0.30)

    # Load Data
    funnel_data = _load_json("plot_funnel_data.json")
    stress_data = _load_json("plot_deliverability_stress_data.json")
    demo_data   = _load_json("plot_demographics_time_data.json")
    miss_data   = _load_json("plot_ext_missingness.json")
    bal_data    = _load_json("plot_ext_balance.json")

    # =========================================================================
    # PANEL A: Automated Intervention
    # =========================================================================
    ax_a = fig.add_subplot(left_gs[0]); ax_a.axis('off')
    _add_panel_label(ax_a, "A")
    _add_chart_title(ax_a, "Automated Intervention")
    ax_a.set_xlim(0, 1); ax_a.set_ylim(0, 1)

    y_base = 0.10 
    y_step = 0.25
    y4 = y_base              # 0.10
    y3 = y_base + y_step     # 0.35
    y2 = y_base + 2*y_step   # 0.60
    y1 = y_base + 3*y_step   # 0.85

    x_icon = 0.22
    x_text = 0.40

    # Execution Box
    ax_a.add_patch(patches.FancyBboxPatch((0.05, y3-0.12), 0.86, (y2-y3)+0.24, boxstyle="round,pad=0.02", 
                                          fc="#F2F4F7", ec=C_PRIMARY, lw=0.6, linestyle='--'))
    ax_a.text(0.88, y2+0.08, "Execution Engine", ha="right", fontsize=FONT_S, color=C_PRIMARY, style='italic', fontweight="bold")

    # Vertical Arrows
    ax_a.annotate("", xy=(x_icon, y2+0.07), xytext=(x_icon, y1-0.07), arrowprops=dict(arrowstyle="->", color=C_NEUTRAL))
    ax_a.annotate("", xy=(x_icon, y3+0.07), xytext=(x_icon, y2-0.07), arrowprops=dict(arrowstyle="->", color=C_NEUTRAL))
    ax_a.annotate("", xy=(x_icon, y4+0.07), xytext=(x_icon, y3-0.07), arrowprops=dict(arrowstyle="->", color=C_NEUTRAL))

    # 1. Signal
    draw_icon_waveform_search(ax_a, x_icon, y1, 0.11, C_NEUTRAL)
    ax_a.text(x_text, y1+0.02, "Signal Analysis", fontweight="bold", fontsize=FONT_S)
    ax_a.text(x_text, y1-0.03, "Identify Fraud Type", fontsize=FONT_S-1, color=C_NEUTRAL)

    # 2. Strategy
    draw_icon_neural_net(ax_a, x_icon, y2, 0.11, C_PRIMARY)
    ax_a.text(x_text, y2+0.02, "Strategy Gen.", fontweight="bold", fontsize=FONT_S, color=C_PRIMARY)
    ax_a.text(x_text, y2-0.03, "Voice & Script Align", fontsize=FONT_S-1, color=C_NEUTRAL)

    # 3. Interaction
    draw_icon_voice_interaction(ax_a, x_icon, y3, 0.11, PALETTE['amber'])
    ax_a.text(x_text, y3+0.02, "Interaction", fontweight="bold", fontsize=FONT_S, color=PALETTE['amber'])
    ax_a.text(x_text, y3-0.03, "Dial & Dissuade", fontsize=FONT_S-1, color=C_NEUTRAL)
    
    # Retry Arc - Left of Interaction
    r_x = x_icon - 0.15 
    ax_a.add_patch(patches.Arc((r_x, y3), 0.08, 0.08, theta1=90, theta2=300, color=C_NEUTRAL, lw=0.6))
    ax_a.arrow(r_x+0.02, y3-0.035, -0.01, 0.01, head_width=0.015, color=C_NEUTRAL, lw=0.6)
    ax_a.text(r_x+0.05, y3, "Retry", rotation=90, va='center', fontsize=FONT_S-2, color=C_NEUTRAL)

    # 4. Result
    draw_icon_chart_v2(ax_a, x_icon, y4, 0.11, C_ACCENT)
    ax_a.text(x_text, y4+0.02, "Result", fontweight="bold", fontsize=FONT_S, color=C_ACCENT)
    ax_a.text(x_text, y4-0.03, "Outcome Logging", fontsize=FONT_S-1, color=C_NEUTRAL)

    # Feedback Loop
    x_fd = 0.97
    x_cn = 0.85
    ax_a.plot([x_fd, x_fd], [y4, y1], color=C_ACCENT, linestyle="--", lw=0.8, alpha=0.6)
    ax_a.plot([x_cn, x_fd], [y1, y1], color=C_ACCENT, linestyle="--", lw=0.8, alpha=0.6)
    ax_a.plot([x_cn, x_fd], [y4, y4], color=C_ACCENT, linestyle="--", lw=0.8, alpha=0.6)
    ax_a.text(x_fd+0.01, (y1+y4)/2, "Feedback Loop", rotation=270, fontsize=FONT_S-1, color=C_ACCENT, va='center', ha='left')

    # =========================================================================
    # PANEL H: Mechanisms (Bottom)
    # =========================================================================
    ax_h = fig.add_subplot(left_gs[1]); ax_h.axis('off')
    _add_panel_label(ax_h, "H")
    _add_chart_title(ax_h, "Exp. 1: Mechanisms")
    ax_h.set_xlim(0, 1); ax_h.set_ylim(0, 1)

    y_inputs = 0.90
    # Inputs
    ax_h.add_patch(patches.Rectangle((0.15, y_inputs-0.08), 0.15, 0.12, fc=C_WHITE, ec=C_PRIMARY, lw=0.6))
    ax_h.plot(np.linspace(0.16, 0.29, 20), [y_inputs-0.02 + 0.04*np.sin(x*50) for x in np.linspace(0, 1, 20)], color=C_PRIMARY, lw=0.8)
    ax_h.text(0.22, y_inputs-0.12, "Voice Cloning", ha="center", fontsize=FONT_S-1)

    ax_h.add_patch(patches.Circle((0.78, y_inputs), 0.04, fc=C_ACCENT, alpha=0.8))
    ax_h.add_patch(patches.Circle((0.74, y_inputs-0.03), 0.04, fc=C_PRIMARY, alpha=0.8))
    ax_h.text(0.76, y_inputs-0.12, "Interaction Survey", ha="center", fontsize=FONT_S-1)

    # Mediation Model
    box_bot = 0.05
    box_h = 0.45
    box_top = box_bot + box_h
    cx = 0.5
    
    ax_h.add_patch(patches.FancyBboxPatch((0.15, box_bot), 0.70, box_h, boxstyle="round,pad=0.02", fc=C_SUBTLE, alpha=0.4, ec="none"))
    ax_h.text(cx, box_top+0.15, "Mediation Model", ha="center", va="top", fontsize=FONT_S, fontweight="bold", color=C_NEUTRAL)
    
    labels = ["Schema Fit", "Affective Trust", "Self-Disclosure"]
    for i, lbl in enumerate(labels):
        py = (box_top - 0.08) - i*0.12
        ax_h.add_patch(patches.FancyBboxPatch((0.25, py-0.04), 0.50, 0.08, boxstyle="round,pad=0.01", fc=C_WHITE, ec=C_ACCENT, lw=0.8))
        ax_h.text(cx, py, lbl, ha="center", va="center", fontsize=FONT_S, color=C_ACCENT)
        if i < 2:
            ax_h.arrow(cx, py-0.04, 0, -0.03, head_width=0.02, color=C_ACCENT, lw=0.6)

    ax_h.annotate("", xy=(0.35, box_top+0.02), xytext=(0.25, y_inputs-0.14), arrowprops=dict(arrowstyle="->", color=C_NEUTRAL, lw=0.8))
    ax_h.annotate("", xy=(0.65, box_top+0.02), xytext=(0.75, y_inputs-0.14), arrowprops=dict(arrowstyle="->", color=C_NEUTRAL, lw=0.8))

    # =========================================================================
    # PANEL I: Stress x Voice (Final Optimized)
    # =========================================================================
    ax_i = fig.add_subplot(left_gs[2]); ax_i.axis('off')
    _add_panel_label(ax_i, "I")
    _add_chart_title(ax_i, "Exp. 2: Stress × Voice")
    ax_i.set_xlim(0, 1); ax_i.set_ylim(0, 1)

    # NEW: Maximized fill
    # Available width ~0.8 (0.2 left margin). cw=0.36 -> 0.72 width. 0.2+0.72=0.92. OK.
    # Available height ~0.6 (Trial flow ~0.25). ch=0.28 -> 0.56 height. 0.32+0.56=0.88. OK.
    
    mx = 0.20
    my = 0.32 
    cw, ch = 0.36, 0.28 

    colors = [["#E3F2FD", "#F1F8E9"], ["#FFF3E0", "#FAFAFA"]]
    texts = [["HA", "LA"], ["HG", "LG"]]
    text_cols = [[C_PRIMARY, C_NEUTRAL], [PALETTE['red'], C_NEUTRAL]]
    rows = ["Auth.", "Gen."]
    cols_txt = ["High (15s)", "Low (None)"]

    # Main Title Top Center
    ax_i.text(mx + cw, my + 2*ch + 0.08, "Stress Condition", ha="center", va="bottom", fontsize=FONT_S, fontweight="bold")

    for r in range(2):
        # r=0 is top row (Auth), r=1 is bottom row (Gen)
        ry = my + (1-r)*ch
        y_center = ry + ch/2
        
        # Row Label (Left)
        ax_i.text(mx-0.02, y_center, rows[r], ha="right", va="center", fontsize=FONT_S, color=C_PRIMARY if r==0 else C_NEUTRAL)
        
        for c in range(2):
            rx = mx + c*cw
            # Draw Box
            ax_i.add_patch(patches.Rectangle((rx, ry), cw, ch, fc=colors[r][c], ec=C_WHITE))
            # Box Text
            ax_i.text(rx+cw/2, y_center, texts[r][c], ha="center", va="center", fontweight="bold", fontsize=FONT_S+1, color=text_cols[r][c])
            
            # Column Labels (Only above top row)
            if r == 0:
                ax_i.text(rx+cw/2, ry+ch+0.02, cols_txt[c], ha="center", va="bottom", fontsize=FONT_S, color=PALETTE['red'] if c==0 else PALETTE['teal'])

    # Y-Axis Label (Far Left)
    ax_i.text(mx-0.12, my+ch, "AI Voice", rotation=90, va="center", ha="center", fontsize=FONT_S, fontweight="bold")

    # Trial Flow (Compressed at bottom)
    y_flow = 0.15
    ax_i.text(0.5, y_flow + 0.10, "Trial Flow", ha="center", fontsize=FONT_S-1, style='italic', color=C_NEUTRAL)
    
    x_s, x_d, x_r = 0.20, 0.50, 0.80
    draw_icon_sound_wave(ax_i, x_s, y_flow, 0.08, C_NEUTRAL)
    ax_i.text(x_s, y_flow-0.08, "Stimulus", ha="center", fontsize=FONT_S-1)

    draw_icon_clock(ax_i, x_d, y_flow, 0.08, PALETTE['red'])
    ax_i.text(x_d, y_flow+0.05, "<15s", ha="center", fontsize=FONT_S-1, color=PALETTE['red'], fontweight="bold",
              bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.9))
    ax_i.text(x_d, y_flow-0.08, "Decision", ha="center", fontsize=FONT_S-1, fontweight="bold")

    ax_i.add_patch(patches.FancyBboxPatch((x_r-0.06, y_flow-0.06), 0.12, 0.12, boxstyle="round,pad=0", fc=C_WHITE, ec=C_NEUTRAL))
    ax_i.text(x_r, y_flow, "RT", ha="center", va="center", fontsize=FONT_S)

    ax_i.annotate("", xy=(x_d-0.08, y_flow), xytext=(x_s+0.08, y_flow), arrowprops=dict(arrowstyle="->", color=C_NEUTRAL))
    ax_i.annotate("", xy=(x_r-0.08, y_flow), xytext=(x_d+0.08, y_flow), arrowprops=dict(arrowstyle="->", color=C_NEUTRAL))

    # =========================================================================
    # PANEL B: Cognitive Bottleneck
    # =========================================================================
    ax_b = fig.add_subplot(rt_gs[0]); ax_b.axis('off')
    _add_panel_label(ax_b, "B")
    _add_chart_title(ax_b, "Cognitive Bottleneck")
    ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1)

    y_stress = 0.85
    stressors = ["Heat", "Cold", "Pollution", "Crowding"]
    sx = [0.14, 0.38, 0.62, 0.86] 
    cols = [PALETTE['red'], PALETTE['cyan'], PALETTE['amber'], C_NEUTRAL]
    
    for i in range(4):
        draw_stressors(ax_b, sx[i], y_stress, 0.12, cols[i], i)
        ax_b.text(sx[i], y_stress+0.1, stressors[i], ha="center", fontsize=FONT_S-1, color=cols[i])
        ax_b.annotate("", xy=(0.5, 0.65), xytext=(sx[i], 0.75), arrowprops=dict(arrowstyle="->", color=C_NEUTRAL, lw=0.6, alpha=0.5))

    draw_icon_funnel_academic(ax_b, 0.5, 0.45, 0.28, C_NEUTRAL)

    ax_b.text(0.02, 0.50, "Bandwidth\nSqueezed", ha="left", va="center", fontsize=FONT_S-1, color=PALETTE['red'], style="italic")
    ax_b.annotate("", xy=(0.28, 0.45), xytext=(0.15, 0.48), arrowprops=dict(arrowstyle="->", color=PALETTE['red'], lw=0.8))

    ax_b.plot(np.linspace(0.1, 0.28, 30), [0.35 + 0.03*np.sin(x*40) for x in np.linspace(0,1,30)], color=PALETTE['red'])
    ax_b.text(0.1, 0.28, "Signal", fontsize=FONT_S, color=PALETTE['red'], fontweight="bold")
    ax_b.annotate("", xy=(0.35, 0.35), xytext=(0.28, 0.35), arrowprops=dict(arrowstyle="->", color=PALETTE['red']))

    ax_b.plot(np.linspace(0.72, 0.9, 30), [0.35 + 0.02*np.sin(x*20) for x in np.linspace(0,1,30)], color=C_PRIMARY)
    ax_b.text(0.9, 0.28, "Warning", ha="right", fontsize=FONT_S, color=C_PRIMARY, fontweight="bold")

    ax_b.add_patch(patches.FancyBboxPatch((0.05, 0.05), 0.40, 0.12, boxstyle="round,pad=0.01", fc="#FFF5F5", ec=PALETTE['red']))
    ax_b.text(0.25, 0.11, "Panic / Comply", ha="center", fontsize=FONT_S-1, fontweight="bold", color=PALETTE['red'])
    ax_b.add_patch(patches.FancyBboxPatch((0.55, 0.05), 0.40, 0.12, boxstyle="round,pad=0.01", fc=C_BG_TEAL_DARK, ec=C_ACCENT))
    ax_b.text(0.75, 0.11, "Verify / Hangup", ha="center", fontsize=FONT_S-1, fontweight="bold", color=C_ACCENT)

    # =========================================================================
    # PANEL C: Age
    # =========================================================================
    ax_c = fig.add_subplot(rt_gs[1])
    _add_panel_label(ax_c, "C")
    _add_chart_title(ax_c, "Age Susceptibility")
    
    age_d = demo_data.get("age_group", {})
    if age_d:
        raw_grps = age_d.get("groups", [])
        counts = age_d.get("n", [])
        rates = age_d.get("rate_per_100k_records", [])
        ci_lo = age_d.get("ci_low", rates)
        ci_hi = age_d.get("ci_high", rates)

        def age_key(s):
            s_clean = s.replace("≤", "").replace("<", "").replace("≥", "").replace("+", "").strip()
            if "25" in s_clean and ("<" in s or "≤" in s): return -1
            if "25" in s_clean and "under" in s.lower(): return -1
            if "66" in s_clean or "65" in s_clean: 
                if "+" in s or ">" in s: return 999
            if "-" in s_clean: return int(s_clean.split("-")[0])
            if "–" in s_clean: return int(s_clean.split("–")[0])
            try: return int(s_clean)
            except: return 50

        if raw_grps:
            zipped = sorted(zip(raw_grps, counts, rates, ci_lo, ci_hi), key=lambda x: age_key(x[0]))
            grps, ns, rs, los, his = zip(*zipped)
            x_pos = np.arange(len(grps))
            tot = sum(ns) if sum(ns) > 0 else 1
            pcts = [n/tot*100 for n in ns]

            ax_c.bar(x_pos, pcts, color=C_PRIMARY, alpha=0.3, width=0.6, label="Pop. Share")
            ax_c.set_ylabel("Share (%)", color=C_PRIMARY, fontsize=FONT_S)
            ax_c.tick_params(axis='y', labelcolor=C_PRIMARY)
            ax_c.set_ylim(0, max(pcts)*1.15)

            ax_c2 = ax_c.twinx()
            y_err = [[r-l for r,l in zip(rs, los)], [h-r for r,h in zip(rs, his)]]
            ax_c2.errorbar(x_pos, rs, yerr=y_err, fmt='o-', color=PALETTE['amber'], lw=1.5, markersize=4, label="Victim Rate")
            ax_c2.set_ylabel("Rate (per 100k)", color=PALETTE['amber'], fontsize=FONT_S)
            ax_c2.tick_params(axis='y', labelcolor=PALETTE['amber'])
            
            ax_c.set_xticks(x_pos)
            ax_c.set_xticklabels(grps, fontsize=FONT_S)
            ax_c2.spines['top'].set_visible(False)
            
            lines1, labs1 = ax_c.get_legend_handles_labels()
            lines2, labs2 = ax_c2.get_legend_handles_labels()
            ax_c.legend(lines1+lines2, labs1+labs2, loc='upper left', frameon=False, fontsize=FONT_S-1)

    _clean_axes(ax_c); ax_c.spines['right'].set_visible(False)

    # =========================================================================
    # PANEL D-G
    # =========================================================================
    # D: Context
    ax_d = fig.add_subplot(rb_gs[0, 0])
    _add_panel_label(ax_d, "D")
    _add_chart_title(ax_d, "Contextual Determinants")
    sections = [("Time", demo_data.get("peak_hours", {}), ["Morning", "Work", "Evening", "Off-peak"], 0, C_PRIMARY),
                ("Day", demo_data.get("weekday", {}), ["Weekday", "Weekend"], 4.5, C_ACCENT),
                ("Gender", demo_data.get("gender", {}), ["Female", "Male"], 7.5, PALETTE['purple'])]
    xticks, xlabels = [], []
    for title, data, order, start_x, col in sections:
        if data.get("groups"):
            g_map = {g: i for i, g in enumerate(data["groups"])}
            indices = [g_map[k] for k in order if k in g_map]
            curr_x = np.arange(len(indices)) + start_x
            rs = [data["rate_per_100k_records"][i] for i in indices]
            lo = [data["ci_low"][i] for i in indices]
            hi = [data["ci_high"][i] for i in indices]
            ax_d.add_patch(patches.Rectangle((start_x-0.5, min(lo)*0.9), len(indices), max(hi)-min(lo)+50, fc=col, alpha=0.05, ec=None))
            ax_d.vlines(curr_x, [0]*len(curr_x), rs, color=col, alpha=0.5)
            yerr = [np.array(rs)-np.array(lo), np.array(hi)-np.array(rs)]
            ax_d.errorbar(curr_x, rs, yerr=yerr, fmt='o', color=col, capsize=2, markersize=4)
            ax_d.text(np.mean(curr_x), max(hi)*1.1, title, ha="center", color=col, fontsize=FONT_S, fontweight="bold")
            xticks.extend(curr_x); xlabels.extend(order)
    if xticks:
        ax_d.set_xticks(xticks); ax_d.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=FONT_S)
        ax_d.set_ylabel("Rate (per 100k)", fontsize=FONT_S); ax_d.set_ylim(bottom=50)
    _clean_axes(ax_d)

    # E: Balance
    ax_e = fig.add_subplot(rb_gs[0, 1])
    _add_panel_label(ax_e, "E")
    _add_chart_title(ax_e, "Covariate Balance")
    if bal_data.get("rows"):
        labels = ["Temp", "PM2.5", "Crowd", "Age", "Male"]
        keys = ["Temperature (C)", "PM2.5", "Crowding ratio", "Age", "Male (indicator)"]
        smds = []
        r_map = {r["covariate"]: r["smd"] for r in bal_data["rows"]}
        for k in keys: smds.append(r_map.get(k, 0))
        y_pos = np.arange(len(labels))
        ax_e.axvspan(-0.1, 0.1, color=C_SUBTLE, alpha=0.5)
        ax_e.axvline(0, color=C_NEUTRAL, lw=0.8)
        ax_e.hlines(y_pos, 0, smds, color=C_ACCENT, lw=1.2)
        ax_e.scatter(smds, y_pos, color=C_ACCENT, s=20)
        ax_e.set_yticks(y_pos); ax_e.set_yticklabels(labels, fontsize=FONT_S)
        ax_e.invert_yaxis(); ax_e.set_xlabel("Std. Mean Diff (SMD)", fontsize=FONT_S); ax_e.set_xlim(-0.15, 0.15)
    _clean_axes(ax_e)

    # F: Stress
    ax_f = fig.add_subplot(rb_gs[1, 0])
    _add_panel_label(ax_f, "F")
    _add_chart_title(ax_f, "Stress Distribution")
    st = miss_data.get("stress", {})
    if st.get("hist_counts"):
        cts = np.array(st["hist_counts"]); edges = np.array(st["hist_edges"]); mids = (edges[:-1] + edges[1:]) / 2
        ax_f.bar(mids, cts, width=np.diff(edges), color=C_PRIMARY, alpha=0.3)
        try: smooth = gaussian_filter1d(cts, sigma=1); ax_f.plot(mids, smooth, color=C_NEUTRAL, lw=1.0)
        except: pass
        q33, q66 = st.get("q33", -0.5), st.get("q66", 0.5)
        ax_f.axvline(q33, color=C_ACCENT, linestyle="--", lw=0.8)
        ax_f.axvline(q66, color=PALETTE['red'], linestyle="--", lw=0.8)
        ax_f.text(q33-0.2, max(cts)*0.9, "Low", ha="right", color=C_ACCENT, fontsize=FONT_S-1, fontweight="bold")
        ax_f.text(q66+0.2, max(cts)*0.9, "High", ha="left", color=PALETTE['red'], fontsize=FONT_S-1, fontweight="bold")
        ax_f.set_xlabel("Stress Index (Z)", fontsize=FONT_S); ax_f.set_ylabel("Freq.", fontsize=FONT_S); ax_f.set_yticks([])
    _clean_axes(ax_f)

    # G: Reach vs Stress
    ax_g = fig.add_subplot(rb_gs[1, 1])
    _add_panel_label(ax_g, "G")
    _add_chart_title(ax_g, "Reach vs. Stress")
    conn = stress_data.get("connect_prob_by_stress", {})
    comp = stress_data.get("complete_prob_by_stress_cond", {})
    if conn.get("groups"):
        g_map = {g: i for i, g in enumerate(conn["groups"])}
        order = ["Low", "Mid", "High"]
        idxs = [g_map[k] for k in order if k in g_map]
        def extract(d): return (np.array([d["p"][i] for i in idxs]), np.array([d["ci_low"][i] for i in idxs]), np.array([d["ci_high"][i] for i in idxs]))
        pc, pcl, pch = extract(conn); pm, pml, pmh = extract(comp); x = np.arange(len(order))
        ax_g.fill_between(x, pc, pm, color='gray', alpha=0.05)
        ax_g.plot(x, pc, 'o-', color=C_ACCENT, label="Connect", markersize=4)
        ax_g.fill_between(x, pcl, pch, color=C_ACCENT, alpha=0.2)
        ax_g.plot(x, pm, 's-', color=PALETTE['red'], label="Complete", markersize=4)
        ax_g.fill_between(x, pml, pmh, color=PALETTE['red'], alpha=0.2)
        ax_g.set_xticks(x); ax_g.set_xticklabels(order, fontsize=FONT_S)
        ax_g.set_ylabel("Probability", fontsize=FONT_S); ax_g.set_ylim(0.7, 1.0)
        ax_g.legend(loc='lower left', frameon=False, fontsize=FONT_S-1, handlelength=1.5)
    _clean_axes(ax_g); ax_g.spines['left'].set_visible(True)

    if not os.path.exists("figures"): os.makedirs("figures")
    plt.savefig(os.path.join("figures", "Figure_01_Framework.pdf"), bbox_inches='tight')
    plt.savefig(os.path.join("figures", "Figure_01_Framework.png"), bbox_inches='tight')
    print("Figure generated successfully.")

if __name__ == "__main__":
    create_fig1()