"""
finance_charts.py — Visualization Layer
=========================================
17+ chart types using matplotlib + seaborn.
Dark theme with curated color palette.
All functions return (fig, ax) tuples.
"""

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for notebooks

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
import numpy as np
import pandas as pd
from datetime import date, timedelta
from collections import defaultdict

from tax_config import (
    get_current_fy, get_fy_start_end, format_indian_currency,
    get_tax_slabs, NEW_REGIME_SLABS, calculate_income_tax,
)

# ─────────────────────────────────────────────────────────────────────────────
# THEME & STYLE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Premium dark theme colors
COLORS = {
    "bg_dark": "#0d1117",
    "bg_card": "#161b22",
    "bg_lighter": "#1c2333",
    "text_primary": "#e6edf3",
    "text_secondary": "#8b949e",
    "text_muted": "#484f58",
    "border": "#30363d",
    "accent_blue": "#58a6ff",
    "accent_green": "#3fb950",
    "accent_purple": "#bc8cff",
    "accent_orange": "#d29922",
    "accent_red": "#f85149",
    "accent_cyan": "#39d2c0",
    "accent_pink": "#f778ba",
    "accent_yellow": "#e3b341",
}

# Curated palette for charts
PALETTE = [
    "#58a6ff",  # Blue
    "#3fb950",  # Green
    "#bc8cff",  # Purple  
    "#d29922",  # Orange/Gold
    "#f85149",  # Red
    "#39d2c0",  # Cyan/Teal
    "#f778ba",  # Pink
    "#e3b341",  # Yellow
    "#79c0ff",  # Light Blue
    "#56d364",  # Light Green
    "#d2a8ff",  # Light Purple
    "#e09b13",  # Amber
]

TYPE_COLORS = {
    "FD": "#58a6ff",
    "RD": "#79c0ff",
    "MF": "#bc8cff",
    "Stocks": "#3fb950",
    "Bonds": "#d29922",
    "Savings": "#39d2c0",
}


def setup_style():
    """Apply the dark premium theme globally."""
    plt.rcParams.update({
        "figure.facecolor": COLORS["bg_dark"],
        "axes.facecolor": COLORS["bg_card"],
        "axes.edgecolor": COLORS["border"],
        "axes.labelcolor": COLORS["text_primary"],
        "axes.grid": True,
        "grid.color": COLORS["border"],
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "text.color": COLORS["text_primary"],
        "xtick.color": COLORS["text_secondary"],
        "ytick.color": COLORS["text_secondary"],
        "legend.facecolor": COLORS["bg_lighter"],
        "legend.edgecolor": COLORS["border"],
        "legend.fontsize": 9,
        "font.family": "sans-serif",
        "font.size": 11,
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "savefig.facecolor": COLORS["bg_dark"],
    })

setup_style()


def _format_inr(x, _):
    """Formatter for Indian Rupee axis labels."""
    if abs(x) >= 1e7:
        return f"₹{x/1e7:.1f}Cr"
    elif abs(x) >= 1e5:
        return f"₹{x/1e5:.1f}L"
    elif abs(x) >= 1e3:
        return f"₹{x/1e3:.0f}K"
    return f"₹{x:.0f}"


def _add_value_labels(ax, bars, fmt="₹{:,.0f}", fontsize=8):
    """Add value labels on top of bar charts."""
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    fmt.format(height),
                    ha="center", va="bottom", fontsize=fontsize,
                    color=COLORS["text_secondary"], fontweight="bold")


def _add_chart_title(ax, title, subtitle=""):
    """Add styled title and subtitle to chart."""
    ax.set_title(title, fontsize=14, fontweight="bold",
                 color=COLORS["text_primary"], pad=15, loc="left")
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes,
                fontsize=9, color=COLORS["text_secondary"], va="bottom")


# ═════════════════════════════════════════════════════════════════════════════
# CHART 1: Portfolio Allocation (Donut)
# ═════════════════════════════════════════════════════════════════════════════

def chart_portfolio_allocation(data: dict, figsize=(10, 7)):
    """Donut chart showing portfolio allocation by investment type."""
    active = [i for i in data["investments"] if not i["exited"]]
    
    type_amounts = defaultdict(float)
    for inv in active:
        type_amounts[inv["investment_type"]] += inv["principal_amount"]
    
    labels = list(type_amounts.keys())
    sizes = list(type_amounts.values())
    colors = [TYPE_COLORS.get(l, PALETTE[i % len(PALETTE)]) for i, l in enumerate(labels)]
    total = sum(sizes)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=colors,
        autopct=lambda pct: f"{pct:.1f}%\n{format_indian_currency(pct/100*total)}",
        startangle=90, pctdistance=0.75,
        wedgeprops=dict(width=0.45, edgecolor=COLORS["bg_dark"], linewidth=2),
        textprops=dict(color=COLORS["text_primary"], fontsize=9),
    )
    
    for autotext in autotexts:
        autotext.set_fontsize(8)
        autotext.set_color(COLORS["text_primary"])
    
    # Center text
    ax.text(0, 0, f"Total\n{format_indian_currency(total)}",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color=COLORS["accent_blue"])
    
    ax.legend(wedges, [f"{l}  ({format_indian_currency(s)})" for l, s in zip(labels, sizes)],
              loc="center left", bbox_to_anchor=(0.85, 0.5), frameon=True,
              facecolor=COLORS["bg_lighter"], edgecolor=COLORS["border"])
    
    ax.set_title("Portfolio Allocation by Investment Type",
                 fontsize=15, fontweight="bold", color=COLORS["text_primary"], pad=20)
    
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 2: Institution Distribution (Horizontal Bar)
# ═════════════════════════════════════════════════════════════════════════════

def chart_institution_distribution(data: dict, figsize=(12, 7)):
    """Horizontal bar chart showing amount per institution."""
    active = [i for i in data["investments"] if not i["exited"]]
    
    inst_amounts = defaultdict(float)
    inst_types = {}
    for inv in active:
        inst_amounts[inv["institution_name"]] += inv["principal_amount"]
        inst_types[inv["institution_name"]] = inv["investment_type"]
    
    # Sort by amount
    sorted_items = sorted(inst_amounts.items(), key=lambda x: x[1])
    names = [x[0] for x in sorted_items]
    amounts = [x[1] for x in sorted_items]
    colors = [TYPE_COLORS.get(inst_types.get(n, ""), PALETTE[0]) for n in names]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    bars = ax.barh(names, amounts, color=colors, edgecolor=COLORS["bg_dark"],
                   linewidth=0.5, height=0.6, alpha=0.9)
    
    # Value labels
    for bar, amount in zip(bars, amounts):
        ax.text(bar.get_width() + max(amounts) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                format_indian_currency(amount),
                ha="left", va="center", fontsize=9,
                color=COLORS["text_secondary"], fontweight="bold")
    
    ax.set_xlabel("")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    _add_chart_title(ax, "Investment by Institution")
    
    # Legend for types
    handles = [mpatches.Patch(color=c, label=t) for t, c in TYPE_COLORS.items()]
    ax.legend(handles=handles, loc="lower right", frameon=True)
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 3: Monthly Interest Income (Grouped Bar)
# ═════════════════════════════════════════════════════════════════════════════

def chart_monthly_interest(monthly_df: pd.DataFrame, fy: str = None, figsize=(14, 6)):
    """Grouped bar chart of monthly interest by investment type."""
    if monthly_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["text_muted"])
        return fig, ax
    
    if fy:
        df = monthly_df[monthly_df["FY"] == fy].copy()
    else:
        df = monthly_df.copy()
    
    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data for selected FY", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["text_muted"])
        return fig, ax
    
    # Pivot: Month x Type
    pivot = df.groupby(["Date", "Investment_Type"])["Interest"].sum().reset_index()
    pivot["Month_Label"] = pivot["Date"].apply(lambda d: d.strftime("%b '%y"))
    
    # Get unique months and types
    months = pivot.groupby("Date")["Month_Label"].first().reset_index()
    months = months.sort_values("Date")
    month_labels = months["Month_Label"].tolist()
    month_dates = months["Date"].tolist()
    types = sorted(pivot["Investment_Type"].unique())
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(month_labels))
    width = 0.8 / len(types)
    
    for i, inv_type in enumerate(types):
        type_data = pivot[pivot["Investment_Type"] == inv_type]
        values = []
        for md in month_dates:
            match = type_data[type_data["Date"] == md]
            values.append(match["Interest"].sum() if not match.empty else 0)
        
        bars = ax.bar(x + i * width - (len(types) - 1) * width / 2,
                      values, width, label=inv_type,
                      color=TYPE_COLORS.get(inv_type, PALETTE[i]),
                      edgecolor=COLORS["bg_dark"], linewidth=0.3, alpha=0.9)
    
    ax.set_xticks(x)
    ax.set_xticklabels(month_labels, rotation=45, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    ax.legend(frameon=True, loc="upper left")
    
    title = f"Monthly Interest Income — FY {fy}" if fy else "Monthly Interest Income (All FYs)"
    _add_chart_title(ax, title)
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 4: FY-wise Total Returns (Stacked Bar)
# ═════════════════════════════════════════════════════════════════════════════

def chart_fy_returns(fy_summary_df: pd.DataFrame, figsize=(12, 6)):
    """Stacked bar chart: Principal + Interest per FY."""
    if fy_summary_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(fy_summary_df))
    width = 0.5
    
    bars1 = ax.bar(x, fy_summary_df["New_Principal_Invested"], width,
                   label="New Principal Invested", color=COLORS["accent_blue"],
                   edgecolor=COLORS["bg_dark"], linewidth=0.5, alpha=0.9)
    
    bars2 = ax.bar(x, fy_summary_df["Interest_Earned"], width,
                   bottom=fy_summary_df["New_Principal_Invested"],
                   label="Interest Earned", color=COLORS["accent_green"],
                   edgecolor=COLORS["bg_dark"], linewidth=0.5, alpha=0.9)
    
    bars3 = ax.bar(x, fy_summary_df["TDS_Deducted"], width,
                   bottom=fy_summary_df["New_Principal_Invested"] + fy_summary_df["Interest_Earned"],
                   label="TDS Deducted", color=COLORS["accent_red"],
                   edgecolor=COLORS["bg_dark"], linewidth=0.5, alpha=0.7)
    
    # Total value line
    ax.plot(x, fy_summary_df["Total_Value"], "o-",
            color=COLORS["accent_yellow"], linewidth=2, markersize=6,
            label="Cumulative Total Value", zorder=5)
    
    ax.set_xticks(x)
    ax.set_xticklabels(fy_summary_df["FY"], fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    ax.legend(frameon=True, loc="upper left")
    
    _add_chart_title(ax, "FY-wise Returns Breakdown",
                     "New investments + Interest earned + TDS deducted per financial year")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 5: TDS vs Tax Liability (Dual Bar)
# ═════════════════════════════════════════════════════════════════════════════

def chart_tds_vs_tax(data: dict, fys: list = None, figsize=(12, 6)):
    """Dual bar: TDS deducted vs actual tax liability per FY."""
    from finance_engine import calculate_total_tax_liability, calculate_fy_wise_summary
    
    if fys is None:
        fys = [get_current_fy()]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(fys))
    width = 0.3
    
    tds_values = []
    tax_values = []
    
    for fy in fys:
        liability = calculate_total_tax_liability(data, fy)
        tds_values.append(liability["total_tds_deducted"])
        tax_values.append(liability["total_tax_liability"])
    
    bars1 = ax.bar(x - width/2, tds_values, width,
                   label="TDS Deducted", color=COLORS["accent_orange"],
                   edgecolor=COLORS["bg_dark"], alpha=0.9)
    bars2 = ax.bar(x + width/2, tax_values, width,
                   label="Actual Tax Liability", color=COLORS["accent_red"],
                   edgecolor=COLORS["bg_dark"], alpha=0.9)
    
    _add_value_labels(ax, bars1, fontsize=9)
    _add_value_labels(ax, bars2, fontsize=9)
    
    ax.set_xticks(x)
    ax.set_xticklabels(fys)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    ax.legend(frameon=True)
    
    _add_chart_title(ax, "TDS Deducted vs Actual Tax Liability",
                     "Compare advance tax paid through TDS vs actual liability")
    
    # Add refund/payable annotations
    for i, fy in enumerate(fys):
        diff = tds_values[i] - tax_values[i]
        label = f"Refund: {format_indian_currency(abs(diff))}" if diff > 0 else \
                f"Payable: {format_indian_currency(abs(diff))}"
        color = COLORS["accent_green"] if diff > 0 else COLORS["accent_red"]
        ax.annotate(label, xy=(i, max(tds_values[i], tax_values[i])),
                    xytext=(0, 15), textcoords="offset points",
                    ha="center", fontsize=9, color=color, fontweight="bold")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 6: Risk Heatmap
# ═════════════════════════════════════════════════════════════════════════════

def chart_risk_heatmap(risk_df: pd.DataFrame, figsize=(12, 6)):
    """Heatmap showing risk distribution across types and institutions."""
    if risk_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    
    # Create pivot table: Risk_Label x Type = sum of Amount
    pivot = risk_df.pivot_table(values="Amount", index="Risk_Label", columns="Type",
                                aggfunc="sum", fill_value=0)
    
    # Order risk labels
    risk_order = ["Very Low", "Low", "Moderate", "High", "Very High"]
    pivot = pivot.reindex([r for r in risk_order if r in pivot.index])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    cmap = sns.color_palette("YlOrRd", as_cmap=True)
    sns.heatmap(pivot, annot=True, fmt=",.0f", cmap=cmap, ax=ax,
                linewidths=2, linecolor=COLORS["bg_dark"],
                cbar_kws={"label": "Amount Invested (₹)", "shrink": 0.8},
                annot_kws={"fontsize": 10, "fontweight": "bold"})
    
    ax.set_ylabel("Risk Level", fontsize=11)
    ax.set_xlabel("Investment Type", fontsize=11)
    _add_chart_title(ax, "Risk Distribution Heatmap",
                     "Investment amounts by risk level and type")
    
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 7: Maturity Timeline (Gantt-style)
# ═════════════════════════════════════════════════════════════════════════════

def chart_maturity_timeline(data: dict, figsize=(14, 7)):
    """Gantt-style timeline showing investment periods and maturities."""
    active = [i for i in data["investments"] if not i["exited"] and i["_maturity_date"]]
    
    if not active:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No active investments with maturity dates",
                ha="center", va="center", transform=ax.transAxes)
        return fig, ax
    
    # Sort by maturity date
    active = sorted(active, key=lambda x: x["_maturity_date"])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    today = date.today()
    
    for i, inv in enumerate(active):
        start = inv["_date_of_investment"]
        end = inv["_maturity_date"]
        color = TYPE_COLORS.get(inv["investment_type"], PALETTE[0])
        
        # Elapsed portion
        elapsed_end = min(today, end)
        ax.barh(i, (elapsed_end - start).days, left=mdates.date2num(start),
                height=0.6, color=color, alpha=0.9,
                edgecolor=COLORS["bg_dark"], linewidth=0.5)
        
        # Remaining portion
        if end > today:
            ax.barh(i, (end - today).days, left=mdates.date2num(today),
                    height=0.6, color=color, alpha=0.3,
                    edgecolor=COLORS["border"], linewidth=0.5, linestyle="--")
        
        # Lock-in marker
        if inv["has_lockin"] and inv["_lockin_end_date"]:
            ax.plot(mdates.date2num(inv["_lockin_end_date"]), i, "D",
                    color=COLORS["accent_red"], markersize=8, zorder=5)
        
        # Amount label
        label = f"{inv['id']} • {inv['institution_name'][:20]} • {format_indian_currency(inv['principal_amount'])}"
        ax.text(mdates.date2num(start) - 10, i, label,
                ha="right", va="center", fontsize=7.5, color=COLORS["text_secondary"])
    
    # Today line
    ax.axvline(x=mdates.date2num(today), color=COLORS["accent_yellow"],
               linewidth=1.5, linestyle="--", alpha=0.8, label="Today")
    
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    
    ax.set_yticks([])
    ax.invert_yaxis()
    
    # Legend
    handles = [mpatches.Patch(color=c, label=t) for t, c in TYPE_COLORS.items()]
    handles.append(plt.Line2D([0], [0], marker="D", color=COLORS["accent_red"],
                              label="Lock-in End", linestyle="None", markersize=8))
    handles.append(plt.Line2D([0], [0], color=COLORS["accent_yellow"],
                              label="Today", linestyle="--", linewidth=1.5))
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8)
    
    _add_chart_title(ax, "Investment Maturity Timeline",
                     "Dark = elapsed, Light = remaining. ♦ = Lock-in end date")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 8: Growth Projection (Line)
# ═════════════════════════════════════════════════════════════════════════════

def chart_growth_projection(projection_df: pd.DataFrame, figsize=(12, 6)):
    """Line chart showing portfolio growth projection."""
    if projection_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.fill_between(projection_df["Year"], 0, projection_df["Principal"],
                    alpha=0.3, color=COLORS["accent_blue"], label="Principal")
    ax.fill_between(projection_df["Year"], projection_df["Principal"],
                    projection_df["Total_Value"],
                    alpha=0.3, color=COLORS["accent_green"], label="Interest/Returns")
    
    ax.plot(projection_df["Year"], projection_df["Total_Value"],
            "o-", color=COLORS["accent_green"], linewidth=2.5, markersize=7,
            label="Total Value", zorder=5)
    ax.plot(projection_df["Year"], projection_df["Principal"],
            "s--", color=COLORS["accent_blue"], linewidth=1.5, markersize=5,
            label="Principal", zorder=4)
    
    # Value annotations
    for _, row in projection_df.iterrows():
        ax.annotate(format_indian_currency(row["Total_Value"]),
                    xy=(row["Year"], row["Total_Value"]),
                    xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=8, color=COLORS["accent_green"],
                    fontweight="bold")
    
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    ax.legend(frameon=True, loc="upper left")
    
    _add_chart_title(ax, "Portfolio Growth Projection (5 Years)",
                     "Based on current interest rates and investment plans")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 9: Platform Distribution (Pie)
# ═════════════════════════════════════════════════════════════════════════════

def chart_platform_distribution(data: dict, figsize=(10, 7)):
    """Pie chart showing investment distribution by platform."""
    active = [i for i in data["investments"] if not i["exited"]]
    
    platform_amounts = defaultdict(float)
    for inv in active:
        platform_amounts[inv["platform"]] += inv["principal_amount"]
    
    # Sort by amount
    sorted_items = sorted(platform_amounts.items(), key=lambda x: x[1], reverse=True)
    labels = [x[0] for x in sorted_items]
    sizes = [x[1] for x in sorted_items]
    colors = PALETTE[:len(labels)]
    total = sum(sizes)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=colors,
        autopct=lambda pct: f"{pct:.1f}%",
        startangle=140, pctdistance=0.78,
        wedgeprops=dict(width=0.4, edgecolor=COLORS["bg_dark"], linewidth=2),
    )
    
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color(COLORS["text_primary"])
    
    ax.text(0, 0, f"Total\n{format_indian_currency(total)}",
            ha="center", va="center", fontsize=12, fontweight="bold",
            color=COLORS["accent_purple"])
    
    ax.legend(wedges, [f"{l}  •  {format_indian_currency(s)}" for l, s in zip(labels, sizes)],
              loc="center left", bbox_to_anchor=(0.85, 0.5), frameon=True)
    
    _add_chart_title(ax, "Platform Distribution",
                     "Investment amount by platform/app")
    
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 10: Govt vs Private (Donut)
# ═════════════════════════════════════════════════════════════════════════════

def chart_govt_vs_private(data: dict, figsize=(8, 6)):
    """Donut chart: Government vs Private investments."""
    active = [i for i in data["investments"] if not i["exited"]]
    
    govt = sum(i["principal_amount"] for i in active if i["is_government"])
    private = sum(i["principal_amount"] for i in active if not i["is_government"])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sizes = [govt, private]
    labels = ["Government", "Private"]
    colors = [COLORS["accent_green"], COLORS["accent_purple"]]
    
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct=lambda p: f"{p:.1f}%\n{format_indian_currency(p/100*sum(sizes))}",
        startangle=90, wedgeprops=dict(width=0.45, edgecolor=COLORS["bg_dark"], linewidth=2),
    )
    
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color(COLORS["text_primary"])
    for t in texts:
        t.set_color(COLORS["text_primary"])
        t.set_fontsize(11)
    
    _add_chart_title(ax, "Government vs Private Split")
    
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 11: Bank vs Non-Bank (Donut)
# ═════════════════════════════════════════════════════════════════════════════

def chart_bank_vs_nonbank(data: dict, figsize=(8, 6)):
    """Donut chart: Bank vs Non-Bank investments."""
    active = [i for i in data["investments"] if not i["exited"]]
    
    bank = sum(i["principal_amount"] for i in active if i["is_bank"])
    nonbank = sum(i["principal_amount"] for i in active if not i["is_bank"])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sizes = [bank, nonbank]
    labels = ["Bank", "Non-Bank (NBFC/MF/Other)"]
    colors = [COLORS["accent_blue"], COLORS["accent_orange"]]
    
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct=lambda p: f"{p:.1f}%\n{format_indian_currency(p/100*sum(sizes))}",
        startangle=90, wedgeprops=dict(width=0.45, edgecolor=COLORS["bg_dark"], linewidth=2),
    )
    
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color(COLORS["text_primary"])
    for t in texts:
        t.set_color(COLORS["text_primary"])
        t.set_fontsize(11)
    
    _add_chart_title(ax, "Bank vs Non-Bank Split")
    
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 12: Tax Slab Visualization (Step Chart)
# ═════════════════════════════════════════════════════════════════════════════

def chart_tax_slabs(taxable_income: float, fy: str = None, figsize=(14, 7)):
    """Step chart showing income mapped to tax slabs."""
    if fy is None:
        fy = get_current_fy()
    
    slabs = get_tax_slabs(fy, "new")
    tax_result = calculate_income_tax(taxable_income, fy, "new")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    slab_colors = ["#1a9850", "#66bd63", "#a6d96a", "#fee08b", "#fdae61", "#f46d43", "#d73027"]
    
    max_income = max(taxable_income * 1.3, 2500000)
    
    # Draw slab regions
    for i, (lower, upper, rate) in enumerate(slabs):
        actual_upper = min(upper, max_income)
        if lower >= max_income:
            break
        
        color = slab_colors[min(i, len(slab_colors) - 1)]
        ax.barh(0, actual_upper - lower, left=lower, height=0.4,
                color=color, alpha=0.7, edgecolor=COLORS["bg_dark"])
        
        # Rate label
        mid = lower + (actual_upper - lower) / 2
        ax.text(mid, 0, f"{rate*100:.0f}%", ha="center", va="center",
                fontsize=11, fontweight="bold", color="white")
        
        # Slab range label
        upper_label = format_indian_currency(actual_upper) if upper != float('inf') else "+"
        ax.text(mid, -0.35, f"{format_indian_currency(lower)}\nto {upper_label}",
                ha="center", va="top", fontsize=7.5, color=COLORS["text_secondary"])
    
    # Income marker
    ax.axvline(x=taxable_income, color=COLORS["accent_yellow"], linewidth=3,
               linestyle="-", alpha=0.9, zorder=10)
    ax.annotate(f"Your Income\n{format_indian_currency(taxable_income)}",
                xy=(taxable_income, 0.2), xytext=(taxable_income, 0.55),
                fontsize=11, fontweight="bold", color=COLORS["accent_yellow"],
                ha="center", arrowprops=dict(arrowstyle="->", color=COLORS["accent_yellow"]))
    
    # Tax payable annotation
    ax.text(0.98, 0.95, 
            f"FY: {fy} (New Regime)\n"
            f"Tax Payable: {format_indian_currency(tax_result['net_tax_payable'])}\n"
            f"Effective Rate: {tax_result['effective_rate']:.1f}%",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color=COLORS["text_primary"],
            bbox=dict(boxstyle="round,pad=0.5", facecolor=COLORS["bg_lighter"],
                      edgecolor=COLORS["accent_blue"], alpha=0.9))
    
    ax.set_xlim(0, max_income)
    ax.set_ylim(-0.6, 0.8)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    
    _add_chart_title(ax, f"Income Tax Slab Visualization — FY {fy}",
                     "New Tax Regime income slabs with your income position")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 13: Interest Rate Comparison (Lollipop)
# ═════════════════════════════════════════════════════════════════════════════

def chart_rate_comparison(data: dict, figsize=(12, 7)):
    """Lollipop chart comparing interest rates across investments."""
    active = [i for i in data["investments"] if not i["exited"] and i["rate_of_interest"] > 0]
    active = sorted(active, key=lambda x: x["rate_of_interest"])
    
    if not active:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    
    labels = [f"{i['id']} • {i['institution_name'][:25]}" for i in active]
    rates = [i["rate_of_interest"] for i in active]
    colors = [TYPE_COLORS.get(i["investment_type"], PALETTE[0]) for i in active]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Stems
    ax.hlines(y=labels, xmin=0, xmax=rates, color=COLORS["border"], linewidth=1.5)
    
    # Dots
    ax.scatter(rates, labels, color=colors, s=120, zorder=5, edgecolors=COLORS["bg_dark"])
    
    # Rate labels
    for rate, label in zip(rates, labels):
        ax.text(rate + 0.3, label, f"{rate:.2f}%", va="center",
                fontsize=9, color=COLORS["text_secondary"], fontweight="bold")
    
    ax.set_xlabel("Interest Rate (%)")
    ax.set_xlim(0, max(rates) + 3)
    
    # Legend
    handles = [mpatches.Patch(color=c, label=t) for t, c in TYPE_COLORS.items()]
    ax.legend(handles=handles, loc="lower right", frameon=True)
    
    _add_chart_title(ax, "Interest Rate Comparison",
                     "Rates across all active investments")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 14: Lock-in Status (Stacked Bar)
# ═════════════════════════════════════════════════════════════════════════════

def chart_lockin_status(data: dict, figsize=(10, 6)):
    """Stacked bar: Locked vs Liquid by investment type."""
    active = [i for i in data["investments"] if not i["exited"]]
    
    type_locked = defaultdict(float)
    type_liquid = defaultdict(float)
    
    for inv in active:
        t = inv["investment_type"]
        if inv["has_lockin"]:
            type_locked[t] += inv["principal_amount"]
        else:
            type_liquid[t] += inv["principal_amount"]
    
    all_types = sorted(set(list(type_locked.keys()) + list(type_liquid.keys())))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(all_types))
    width = 0.5
    
    locked = [type_locked.get(t, 0) for t in all_types]
    liquid = [type_liquid.get(t, 0) for t in all_types]
    
    ax.bar(x, liquid, width, label="Liquid / No Lock-in",
           color=COLORS["accent_green"], alpha=0.9, edgecolor=COLORS["bg_dark"])
    ax.bar(x, locked, width, bottom=liquid, label="Locked-in",
           color=COLORS["accent_red"], alpha=0.7, edgecolor=COLORS["bg_dark"])
    
    ax.set_xticks(x)
    ax.set_xticklabels(all_types)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    ax.legend(frameon=True)
    
    _add_chart_title(ax, "Lock-in vs Liquid Investments",
                     "Amount locked vs freely accessible by type")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 15: TDS Waiver Impact (Waterfall)
# ═════════════════════════════════════════════════════════════════════════════

def chart_tds_waiver_impact(tds_df: pd.DataFrame, figsize=(12, 6)):
    """Waterfall chart showing tax saved through TDS waivers."""
    if tds_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No TDS data available", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["text_muted"])
        return fig, ax
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Group by waiver status
    waiver = tds_df[tds_df["Waiver_Applied"] == True]
    no_waiver = tds_df[tds_df["Waiver_Applied"] == False]
    
    tds_without_waiver = no_waiver["TDS_Deducted"].sum()
    tds_saved = waiver["Interest_Earned"].sum() * 0.10  # TDS that would have been deducted
    total_interest = tds_df["Interest_Earned"].sum()
    net_received = total_interest - tds_without_waiver
    
    categories = ["Total\nInterest", "TDS\nDeducted", "TDS\nSaved (15G/H)", "Net\nReceived"]
    values = [total_interest, -tds_without_waiver, tds_saved, net_received]
    
    cumulative = [0]
    for v in values[:-1]:
        cumulative.append(cumulative[-1] + v)
    
    colors_bar = [COLORS["accent_blue"], COLORS["accent_red"],
                  COLORS["accent_green"], COLORS["accent_cyan"]]
    
    bars = ax.bar(categories, [abs(v) for v in values], bottom=[
        0, total_interest - tds_without_waiver, 
        total_interest - tds_without_waiver, 0
    ], color=colors_bar, edgecolor=COLORS["bg_dark"], alpha=0.9, width=0.5)
    
    # Simpler approach - just bar chart
    ax.clear()
    bars = ax.bar(categories, [total_interest, tds_without_waiver, tds_saved, net_received],
                  color=colors_bar, edgecolor=COLORS["bg_dark"], alpha=0.9, width=0.5)
    
    _add_value_labels(ax, bars, fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    
    _add_chart_title(ax, "TDS & Waiver Impact Analysis",
                     "Interest earned, TDS deducted, TDS saved via Form 15G/15H")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 16: Year-wise Compounding (Area)
# ═════════════════════════════════════════════════════════════════════════════

def chart_compounding_area(returns_df: pd.DataFrame, figsize=(14, 6)):
    """Area chart showing cumulative returns over FYs."""
    if returns_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = returns_df["FY"]
    
    ax.fill_between(x, 0, returns_df["Cumulative_Principal"],
                    alpha=0.4, color=COLORS["accent_blue"], label="Cumulative Principal")
    ax.fill_between(x, returns_df["Cumulative_Principal"], returns_df["Total_Till_Now"],
                    alpha=0.4, color=COLORS["accent_green"], label="Cumulative Interest")
    
    ax.plot(x, returns_df["Total_Till_Now"], "o-",
            color=COLORS["accent_green"], linewidth=2, markersize=7, label="Total Till Now")
    ax.plot(x, returns_df["Final_Expected_Total"], "s--",
            color=COLORS["accent_yellow"], linewidth=1.5, markersize=5,
            label="Final Expected Total")
    
    # Annotations
    for _, row in returns_df.iterrows():
        ax.annotate(format_indian_currency(row["Total_Till_Now"]),
                    xy=(row["FY"], row["Total_Till_Now"]),
                    xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8, color=COLORS["accent_green"])
    
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    ax.legend(frameon=True, loc="upper left")
    
    _add_chart_title(ax, "Year-wise Compounding & Growth",
                     "Principal + Interest accumulated over financial years with future projections")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# CHART 17: Monthly Cash Flow (Line)
# ═════════════════════════════════════════════════════════════════════════════

def chart_monthly_cashflow(monthly_df: pd.DataFrame, figsize=(14, 6)):
    """Line chart showing expected monthly interest/payout."""
    if monthly_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    
    # Aggregate by month
    monthly_agg = monthly_df.groupby("Date")["Interest"].sum().reset_index()
    monthly_agg = monthly_agg.sort_values("Date")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.fill_between(monthly_agg["Date"], 0, monthly_agg["Interest"],
                    alpha=0.3, color=COLORS["accent_cyan"])
    ax.plot(monthly_agg["Date"], monthly_agg["Interest"],
            "-", color=COLORS["accent_cyan"], linewidth=2, label="Monthly Interest")
    
    # Rolling average
    if len(monthly_agg) > 3:
        rolling = monthly_agg["Interest"].rolling(window=3, min_periods=1).mean()
        ax.plot(monthly_agg["Date"], rolling, "--",
                color=COLORS["accent_orange"], linewidth=1.5, label="3-Month Avg")
    
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)
    
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    ax.legend(frameon=True)
    
    _add_chart_title(ax, "Monthly Interest Cash Flow",
                     "Total interest earned each month across all investments")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# BONUS: Capital Gains Summary Bar
# ═════════════════════════════════════════════════════════════════════════════

def chart_capital_gains_summary(cg_df: pd.DataFrame, figsize=(12, 6)):
    """Bar chart showing capital gains/losses per investment."""
    if cg_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No capital gains data", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["text_muted"])
        return fig, ax
    
    fig, ax = plt.subplots(figsize=figsize)
    
    labels = [f"{row['ID']}\n{row['Institution'][:15]}" for _, row in cg_df.iterrows()]
    gains = cg_df["Gain/Loss"].values
    colors = [COLORS["accent_green"] if g >= 0 else COLORS["accent_red"] for g in gains]
    
    bars = ax.bar(labels, gains, color=colors, edgecolor=COLORS["bg_dark"],
                  alpha=0.9, width=0.5)
    
    # Value labels
    for bar, gain in zip(bars, gains):
        y_pos = bar.get_height() if gain >= 0 else bar.get_height()
        va = "bottom" if gain >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2., y_pos,
                format_indian_currency(gain),
                ha="center", va=va, fontsize=8,
                color=COLORS["text_secondary"], fontweight="bold")
    
    # Types and holding period
    for i, (_, row) in enumerate(cg_df.iterrows()):
        ax.text(i, 0, f"{row['Gain Type']}\n({row['Holding (months)']}m)",
                ha="center", va="bottom" if gains[i] < 0 else "top",
                fontsize=7, color=COLORS["text_muted"])
    
    ax.axhline(y=0, color=COLORS["text_muted"], linewidth=0.5)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
    
    _add_chart_title(ax, "Capital Gains / Losses Summary",
                     "Unrealized gains on stocks, mutual funds, and bonds")
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# DASHBOARD: All Charts in One View
# ═════════════════════════════════════════════════════════════════════════════

def generate_summary_dashboard(data: dict, monthly_df, fy_summary_df, risk_df,
                                returns_df, projection_df, cg_df, tds_df,
                                fy=None, figsize=(24, 32)):
    """Generate a comprehensive multi-panel dashboard."""
    if fy is None:
        fy = get_current_fy()
    
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(4, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # Row 1
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    
    # Row 2
    ax4 = fig.add_subplot(gs[1, :2])
    ax5 = fig.add_subplot(gs[1, 2])
    
    # Row 3
    ax6 = fig.add_subplot(gs[2, :2])
    ax7 = fig.add_subplot(gs[2, 2])
    
    # Row 4
    ax8 = fig.add_subplot(gs[3, :])
    
    # Populate panels (simplified versions)
    # Panel 1: Portfolio Allocation (mini)
    active = [i for i in data["investments"] if not i["exited"]]
    type_amounts = defaultdict(float)
    for inv in active:
        type_amounts[inv["investment_type"]] += inv["principal_amount"]
    if type_amounts:
        sizes = list(type_amounts.values())
        labels = list(type_amounts.keys())
        colors = [TYPE_COLORS.get(l, PALETTE[0]) for l in labels]
        ax1.pie(sizes, labels=labels, colors=colors, autopct="%1.0f%%",
                startangle=90, wedgeprops=dict(width=0.45, edgecolor=COLORS["bg_dark"]),
                textprops=dict(fontsize=8, color=COLORS["text_primary"]))
        ax1.set_title("Portfolio Mix", fontsize=10, color=COLORS["text_primary"], fontweight="bold")
    
    # Panel 2: Govt vs Private
    govt = sum(i["principal_amount"] for i in active if i["is_government"])
    pvt = sum(i["principal_amount"] for i in active if not i["is_government"])
    ax2.pie([govt, pvt], labels=["Govt", "Private"],
            colors=[COLORS["accent_green"], COLORS["accent_purple"]],
            autopct="%1.0f%%", startangle=90,
            wedgeprops=dict(width=0.45, edgecolor=COLORS["bg_dark"]),
            textprops=dict(fontsize=8, color=COLORS["text_primary"]))
    ax2.set_title("Govt vs Private", fontsize=10, color=COLORS["text_primary"], fontweight="bold")
    
    # Panel 3: Bank vs Non-Bank
    bank = sum(i["principal_amount"] for i in active if i["is_bank"])
    nb = sum(i["principal_amount"] for i in active if not i["is_bank"])
    ax3.pie([bank, nb], labels=["Bank", "Non-Bank"],
            colors=[COLORS["accent_blue"], COLORS["accent_orange"]],
            autopct="%1.0f%%", startangle=90,
            wedgeprops=dict(width=0.45, edgecolor=COLORS["bg_dark"]),
            textprops=dict(fontsize=8, color=COLORS["text_primary"]))
    ax3.set_title("Bank vs Non-Bank", fontsize=10, color=COLORS["text_primary"], fontweight="bold")
    
    # Panel 4: FY Returns
    if not fy_summary_df.empty:
        x = np.arange(len(fy_summary_df))
        ax4.bar(x, fy_summary_df["Interest_Earned"], 0.4, color=COLORS["accent_green"], label="Interest")
        ax4.bar(x, fy_summary_df["TDS_Deducted"], 0.4, bottom=fy_summary_df["Interest_Earned"],
                color=COLORS["accent_red"], alpha=0.7, label="TDS")
        ax4.set_xticks(x)
        ax4.set_xticklabels(fy_summary_df["FY"], fontsize=9)
        ax4.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
        ax4.legend(fontsize=8, frameon=True)
        ax4.set_title("FY-wise Interest & TDS", fontsize=10, color=COLORS["text_primary"], fontweight="bold")
    
    # Panel 5: Risk distribution
    if not risk_df.empty:
        risk_counts = risk_df.groupby("Risk_Label")["Amount"].sum()
        risk_order = ["Very Low", "Low", "Moderate", "High", "Very High"]
        risk_colors = ["#1a9850", "#66bd63", "#fee08b", "#f46d43", "#d73027"]
        ordered = [(r, risk_counts.get(r, 0)) for r in risk_order if r in risk_counts.index]
        if ordered:
            r_labels, r_values = zip(*ordered)
            r_colors = [risk_colors[risk_order.index(r)] for r in r_labels]
            ax5.barh(list(r_labels), list(r_values), color=r_colors, edgecolor=COLORS["bg_dark"])
            ax5.xaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
            ax5.set_title("Risk Distribution", fontsize=10, color=COLORS["text_primary"], fontweight="bold")
    
    # Panel 6: Growth projection
    if not projection_df.empty:
        ax6.fill_between(projection_df["Year"], 0, projection_df["Total_Value"],
                         alpha=0.3, color=COLORS["accent_green"])
        ax6.plot(projection_df["Year"], projection_df["Total_Value"], "o-",
                 color=COLORS["accent_green"], linewidth=2)
        ax6.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
        ax6.set_title("Growth Projection", fontsize=10, color=COLORS["text_primary"], fontweight="bold")
    
    # Panel 7: Lock-in
    type_locked = defaultdict(float)
    type_liquid = defaultdict(float)
    for inv in active:
        t = inv["investment_type"]
        if inv["has_lockin"]:
            type_locked[t] += inv["principal_amount"]
        else:
            type_liquid[t] += inv["principal_amount"]
    all_types = sorted(set(list(type_locked.keys()) + list(type_liquid.keys())))
    if all_types:
        x = np.arange(len(all_types))
        liq = [type_liquid.get(t, 0) for t in all_types]
        loc = [type_locked.get(t, 0) for t in all_types]
        ax7.bar(x, liq, 0.5, color=COLORS["accent_green"], alpha=0.9, label="Liquid")
        ax7.bar(x, loc, 0.5, bottom=liq, color=COLORS["accent_red"], alpha=0.7, label="Locked")
        ax7.set_xticks(x)
        ax7.set_xticklabels(all_types, fontsize=8)
        ax7.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
        ax7.legend(fontsize=8, frameon=True)
        ax7.set_title("Lock-in Status", fontsize=10, color=COLORS["text_primary"], fontweight="bold")
    
    # Panel 8: Monthly cashflow
    if not monthly_df.empty:
        monthly_agg = monthly_df.groupby("Date")["Interest"].sum().reset_index().sort_values("Date")
        ax8.fill_between(monthly_agg["Date"], 0, monthly_agg["Interest"],
                         alpha=0.3, color=COLORS["accent_cyan"])
        ax8.plot(monthly_agg["Date"], monthly_agg["Interest"], "-",
                 color=COLORS["accent_cyan"], linewidth=1.5)
        ax8.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        ax8.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax8.yaxis.set_major_formatter(mticker.FuncFormatter(_format_inr))
        ax8.set_title("Monthly Cash Flow", fontsize=10, color=COLORS["text_primary"], fontweight="bold")
        plt.setp(ax8.get_xticklabels(), rotation=45, ha="right")
    
    fig.suptitle(f"Personal Finance Dashboard — FY {fy}",
                 fontsize=18, fontweight="bold", color=COLORS["accent_blue"], y=0.98)
    
    return fig
