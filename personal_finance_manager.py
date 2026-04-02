# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 💰 Personal Finance Manager & Tax Liability Monitor
# 
# **Comprehensive offline tool for managing personal investments and monitoring tax liabilities in India.**
# 
# Supports: Fixed Deposits, Recurring Deposits, Mutual Funds, Stocks, Bonds, Savings Accounts
# 
# ---
# 
# ### Features
# - 📊 Portfolio overview with 17+ interactive visualizations
# - 🏦 FY-wise and month-wise interest breakdowns
# - 💸 TDS calculations with waiver (Form 15G/15H) analysis
# - 📈 Capital gains tracking (STCG/LTCG)
# - 🎯 Income tax slab visualization (New & Old Regime)
# - 📅 Maturity timeline and cash flow projections
# - ⚖️ Risk analysis and diversification metrics

# %% [markdown]
# ## 1. Setup & Imports

# %%
import sys
import os
import json
import warnings
from datetime import date, datetime
from IPython.display import display, HTML, Markdown

# Ensure the current directory is in the path
sys.path.insert(0, os.path.dirname(os.path.abspath("__file__")))

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Import project modules
from tax_config import (
    get_current_fy, get_fy_from_date, get_all_fys, get_fy_start_end,
    format_indian_currency, calculate_income_tax, get_tax_slabs,
    NEW_REGIME_SLABS, OLD_REGIME_SLABS, TDS_RATES, CAPITAL_GAINS_TAX,
    DEDUCTIONS, REBATE_87A,
)
from finance_engine import (
    load_investments, get_active_investments, investments_to_dataframe,
    generate_all_monthly_schedules, calculate_fy_wise_summary,
    calculate_tds_per_investment, calculate_tds_waiver_recommendations,
    calculate_all_capital_gains, portfolio_summary, risk_analysis,
    maturity_timeline, growth_projection, calculate_total_tax_liability,
    year_wise_returns_table, calculate_fy_interest,
)
from finance_charts import (
    setup_style,
    chart_portfolio_allocation, chart_institution_distribution,
    chart_monthly_interest, chart_fy_returns,
    chart_tds_vs_tax, chart_risk_heatmap, chart_maturity_timeline,
    chart_growth_projection, chart_platform_distribution,
    chart_govt_vs_private, chart_bank_vs_nonbank,
    chart_tax_slabs, chart_rate_comparison, chart_lockin_status,
    chart_tds_waiver_impact, chart_compounding_area,
    chart_monthly_cashflow, chart_capital_gains_summary,
    generate_summary_dashboard,
)

# Apply premium dark theme
setup_style()

# Configure pandas display
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 50)
pd.set_option("display.float_format", lambda x: f"₹{x:,.2f}" if abs(x) > 100 else f"{x:.2f}")
pd.set_option("display.max_colwidth", 40)

print("✅ All modules loaded successfully!")
print(f"📅 Today: {date.today().strftime('%d %B %Y')}")
print(f"📆 Current Financial Year: {get_current_fy()}")

# %% [markdown]
# ## 2. Load Investment Data

# %%
# ─── Load data from JSON ─────────────────────────────────────────────────────
DATA_FILE = "investments.json"
data = load_investments(DATA_FILE)

profile = data["investor_profile"]
investments = data["investments"]
active_investments = get_active_investments(data)

print(f"👤 Investor: {profile['name']}")
print(f"🆔 PAN: {profile['pan']}")
print(f"👴 Senior Citizen: {'Yes' if profile['is_senior_citizen'] else 'No'}")
print(f"👥 Default Nominee: {profile['default_nominee']}")
print()
print(f"📦 Total Investments Loaded: {len(investments)}")
print(f"✅ Active Investments: {len(active_investments)}")
print(f"🚪 Exited Investments: {len(investments) - len(active_investments)}")

# %% [markdown]
# ## 3. Portfolio Overview — Summary Cards

# %%
# ─── Portfolio Summary ────────────────────────────────────────────────────────
summary = portfolio_summary(data)

# Display as styled summary cards
display(HTML(f"""
<div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 24px; margin: 10px 0;">
  <h2 style="color: #58a6ff; margin-top: 0;">📊 Portfolio Summary</h2>
  <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px;">
    <div style="background: #1c2333; padding: 16px; border-radius: 8px; border-left: 4px solid #58a6ff;">
      <div style="color: #8b949e; font-size: 12px;">Total Invested (Active)</div>
      <div style="color: #e6edf3; font-size: 20px; font-weight: bold;">{format_indian_currency(summary['active_invested'])}</div>
    </div>
    <div style="background: #1c2333; padding: 16px; border-radius: 8px; border-left: 4px solid #3fb950;">
      <div style="color: #8b949e; font-size: 12px;">Current Value</div>
      <div style="color: #3fb950; font-size: 20px; font-weight: bold;">{format_indian_currency(summary['total_current_value'])}</div>
    </div>
    <div style="background: #1c2333; padding: 16px; border-radius: 8px; border-left: 4px solid #bc8cff;">
      <div style="color: #8b949e; font-size: 12px;">Total Interest Earned</div>
      <div style="color: #bc8cff; font-size: 20px; font-weight: bold;">{format_indian_currency(summary['total_interest_earned'])}</div>
    </div>
    <div style="background: #1c2333; padding: 16px; border-radius: 8px; border-left: 4px solid #d29922;">
      <div style="color: #8b949e; font-size: 12px;">Returns %</div>
      <div style="color: #d29922; font-size: 20px; font-weight: bold;">{summary['returns_percentage']:.1f}%</div>
    </div>
  </div>
</div>
"""))

# Type-wise breakdown
print("\n📋 Investment Type Breakdown:")
print("=" * 70)
for inv_type, info in sorted(summary["type_breakdown"].items()):
    pct = (info["invested"] / summary["active_invested"] * 100) if summary["active_invested"] > 0 else 0
    print(f"  {inv_type:<10} | {info['count']} investments | "
          f"Invested: {format_indian_currency(info['invested']):>15} | "
          f"Current: {format_indian_currency(info['current']):>15} | {pct:.1f}%")

# %% [markdown]
# ## 4. Full Investment Details Table

# %%
# ─── Detailed Investment Table ────────────────────────────────────────────────
inv_df = investments_to_dataframe(data)

# Style the dataframe
display(HTML("<h3 style='color: #58a6ff;'>📋 All Investments</h3>"))

# Format for display
display_df = inv_df[[
    "ID", "Institution", "Type", "Sub Type", "Rate (%)", 
    "Principal (₹)", "Final Amount (₹)", "Payout",
    "Date Invested", "Maturity Date", "Lock-in", "Exited",
    "Platform", "TDS Waiver", "Nominee"
]].copy()

print(display_df.to_string(index=False))

# %% [markdown]
# ## 5. Financial Year Selection

# %%
# ─── FY Selection (Change this to analyze different years) ────────────────────
# By default: Current FY
SELECTED_FY = get_current_fy()

# Available FYs in data
available_fys = get_all_fys("2023-24")

print(f"📆 Selected Financial Year: {SELECTED_FY}")
print(f"📅 FY Range: ", end="")
fy_start, fy_end = get_fy_start_end(SELECTED_FY)
print(f"{fy_start.strftime('%d %b %Y')} → {fy_end.strftime('%d %b %Y')}")
print(f"\n📋 All Available FYs: {', '.join(available_fys)}")
print("\n💡 Change SELECTED_FY above to analyze a different year.")

# %% [markdown]
# ## 6. Interest & Returns Analysis

# %% [markdown]
# ### 6.1 Month-wise Interest Breakdown

# %%
# ─── Generate Monthly Schedules ───────────────────────────────────────────────
monthly_df = generate_all_monthly_schedules(data)

# Show monthly summary for selected FY
if not monthly_df.empty:
    fy_monthly = monthly_df[monthly_df["FY"] == SELECTED_FY]
    
    if not fy_monthly.empty:
        monthly_pivot = fy_monthly.pivot_table(
            values="Interest", index=["Month", "Month_Num"],
            columns="Investment_Type", aggfunc="sum", fill_value=0
        ).reset_index()
        monthly_pivot = monthly_pivot.sort_values("Month_Num")
        monthly_pivot = monthly_pivot.drop("Month_Num", axis=1)
        monthly_pivot["Total"] = monthly_pivot.select_dtypes(include=[np.number]).sum(axis=1)
        
        print(f"📊 Monthly Interest Breakdown — FY {SELECTED_FY}")
        print("=" * 80)
        print(monthly_pivot.to_string(index=False, float_format=lambda x: f"₹{x:,.0f}"))
        print(f"\n{'Total Interest in FY':>20}: {format_indian_currency(fy_monthly['Interest'].sum())}")
    else:
        print(f"No interest data for FY {SELECTED_FY}")

# %%
# ─── Chart: Monthly Interest Income ──────────────────────────────────────────
fig, ax = chart_monthly_interest(monthly_df, fy=SELECTED_FY)
plt.show()

# %%
# ─── Chart: Monthly Interest Income (All FYs) ────────────────────────────────
fig, ax = chart_monthly_interest(monthly_df, fy=None)
plt.show()

# %% [markdown]
# ### 6.2 FY-wise Returns Summary

# %%
# ─── FY-wise summary ─────────────────────────────────────────────────────────
fy_summary_df = calculate_fy_wise_summary(data)

print("📊 Financial Year-wise Returns Summary")
print("=" * 120)
print(fy_summary_df.to_string(index=False, float_format=lambda x: f"₹{x:,.0f}"))

# %%
# ─── Chart: FY Returns ───────────────────────────────────────────────────────
fig, ax = chart_fy_returns(fy_summary_df)
plt.show()

# %% [markdown]
# ### 6.3 Year-wise Complete Returns Table
# 
# **Principal + Interest that year = Total till now + Amount will earn till final = Final total**

# %%
# ─── Year-wise returns breakdown ──────────────────────────────────────────────
returns_df = year_wise_returns_table(data)

print("📊 Year-wise Returns Breakdown — Complete View")
print("=" * 140)
for _, row in returns_df.iterrows():
    print(f"\n  FY {row['FY']}:")
    print(f"    New Principal:        {format_indian_currency(row['New_Principal']):>15}")
    print(f"    Interest This FY:     {format_indian_currency(row['Interest_This_FY']):>15}")
    print(f"    Total This FY:        {format_indian_currency(row['Total_This_FY']):>15}")
    print(f"    ─────────────────────────────────────")
    print(f"    Cumulative Principal: {format_indian_currency(row['Cumulative_Principal']):>15}")
    print(f"    Cumulative Interest:  {format_indian_currency(row['Cumulative_Interest']):>15}")
    print(f"    Total Till Now:       {format_indian_currency(row['Total_Till_Now']):>15}")
    print(f"    Remaining Expected:   {format_indian_currency(row['Remaining_Expected_Interest']):>15}")
    print(f"    Final Expected Total: {format_indian_currency(row['Final_Expected_Total']):>15}")

# %%
# ─── Chart: Compounding Area ─────────────────────────────────────────────────
fig, ax = chart_compounding_area(returns_df)
plt.show()

# %% [markdown]
# ## 7. TDS & Tax Analysis

# %% [markdown]
# ### 7.1 TDS Deducted per Investment

# %%
# ─── TDS breakdown for selected FY ───────────────────────────────────────────
tds_df = calculate_tds_per_investment(data, SELECTED_FY)

if not tds_df.empty:
    print(f"💸 TDS Breakdown — FY {SELECTED_FY}")
    print("=" * 120)
    print(tds_df.to_string(index=False, float_format=lambda x: f"₹{x:,.0f}"))
    
    total_interest = tds_df["Interest_Earned"].sum()
    total_tds = tds_df["TDS_Deducted"].sum()
    print(f"\n{'Total Interest Earned':>25}: {format_indian_currency(total_interest)}")
    print(f"{'Total TDS Deducted':>25}: {format_indian_currency(total_tds)}")
    print(f"{'Net Interest (after TDS)':>25}: {format_indian_currency(total_interest - total_tds)}")
else:
    print(f"No TDS-applicable interest in FY {SELECTED_FY}")

# %%
# ─── Chart: TDS Waiver Impact ────────────────────────────────────────────────
fig, ax = chart_tds_waiver_impact(tds_df)
plt.show()

# %% [markdown]
# ### 7.2 Income Tax Liability

# %%
# ─── Total tax liability for selected FY ──────────────────────────────────────
tax_liability = calculate_total_tax_liability(data, SELECTED_FY)

display(HTML(f"""
<div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 24px; margin: 10px 0;">
  <h2 style="color: #f85149; margin-top: 0;">🏛️ Tax Liability — FY {SELECTED_FY}</h2>
  <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px;">
    <div style="background: #1c2333; padding: 16px; border-radius: 8px;">
      <div style="color: #8b949e; font-size: 12px;">Income Breakdown</div>
      <div style="color: #e6edf3; font-size: 13px; margin-top: 8px;">
        Salary: {format_indian_currency(tax_liability['salary_income'])}<br>
        FD/RD Interest: {format_indian_currency(tax_liability['fd_rd_interest'])}<br>
        Bond Interest: {format_indian_currency(tax_liability['bond_interest'])}<br>
        Savings Interest: {format_indian_currency(tax_liability['savings_interest'])}<br>
        Other Income: {format_indian_currency(tax_liability['other_income'])}<br>
        <strong style="color: #58a6ff;">Gross: {format_indian_currency(tax_liability['gross_income'])}</strong>
      </div>
    </div>
    <div style="background: #1c2333; padding: 16px; border-radius: 8px;">
      <div style="color: #8b949e; font-size: 12px;">Deductions & Taxable Income</div>
      <div style="color: #e6edf3; font-size: 13px; margin-top: 8px;">
        80TTA/80TTB: {format_indian_currency(tax_liability['deduction_80tta'])}<br>
        80C: {format_indian_currency(tax_liability['deduction_80c'])}<br>
        <strong style="color: #d29922;">Taxable: {format_indian_currency(tax_liability['taxable_income'])}</strong><br><br>
        STCG: {format_indian_currency(tax_liability['total_stcg'])}<br>
        LTCG: {format_indian_currency(tax_liability['total_ltcg'])}
      </div>
    </div>
    <div style="background: #1c2333; padding: 16px; border-radius: 8px;">
      <div style="color: #8b949e; font-size: 12px;">Tax Payable / Refund</div>
      <div style="color: #e6edf3; font-size: 13px; margin-top: 8px;">
        Income Tax: {format_indian_currency(tax_liability['income_tax']['net_tax_payable'])}<br>
        STCG Tax: {format_indian_currency(tax_liability['stcg_tax'])}<br>
        LTCG Tax: {format_indian_currency(tax_liability['ltcg_tax'])}<br>
        <strong>Total Tax: {format_indian_currency(tax_liability['total_tax_liability'])}</strong><br>
        TDS Deducted: {format_indian_currency(tax_liability['total_tds_deducted'])}<br>
        <strong style="color: {'#3fb950' if tax_liability['net_tax_payable'] <= 0 else '#f85149'};">
          {'Refund: ' + format_indian_currency(tax_liability['refund_due']) if tax_liability['refund_due'] > 0 else 'Payable: ' + format_indian_currency(tax_liability['balance_tax_due'])}
        </strong>
      </div>
    </div>
  </div>
</div>
"""))

# Slab-wise breakdown
print("\n📊 Slab-wise Tax Breakdown (New Regime):")
print("-" * 60)
for slab in tax_liability["income_tax"]["slab_breakdown"]:
    upper = format_indian_currency(slab["upper"]) if slab["upper"] else "Above"
    print(f"  {format_indian_currency(slab['lower']):>12} → {upper:>12}  "
          f"@ {slab['rate']*100:>5.0f}%  "
          f"= {format_indian_currency(slab['tax']):>12}")
print(f"\n  Effective Tax Rate: {tax_liability['income_tax']['effective_rate']:.1f}%")

# %% [markdown]
# ### 7.3 Tax Slab Visualization

# %%
# ─── Chart: Tax Slab with Income Position ────────────────────────────────────
fig, ax = chart_tax_slabs(tax_liability["taxable_income"], fy=SELECTED_FY)
plt.show()

# %% [markdown]
# ### 7.4 TDS vs Tax Liability (Multi-FY)

# %%
# ─── Chart: TDS vs Tax across FYs ────────────────────────────────────────────
fig, ax = chart_tds_vs_tax(data, fys=available_fys)
plt.show()

# %% [markdown]
# ### 7.5 TDS Waiver Filing Recommendations

# %%
# ─── TDS Waiver Recommendations ──────────────────────────────────────────────
waiver_df = calculate_tds_waiver_recommendations(data)

if not waiver_df.empty:
    print("📝 TDS Waiver Filing Recommendations (Form 15G/15H)")
    print("=" * 120)
    print(waiver_df.to_string(index=False, float_format=lambda x: f"₹{x:,.0f}"))
    print("\n💡 Tip: File Form 15G/15H at the start of each FY to avoid TDS deduction on interest.")
else:
    print("✅ No TDS waiver filings required for upcoming FYs.")

# %% [markdown]
# ## 8. Capital Gains Analysis

# %%
# ─── Capital Gains Summary ───────────────────────────────────────────────────
cg_df = calculate_all_capital_gains(data)

if not cg_df.empty:
    print("📈 Capital Gains Summary (Stocks, MFs, Bonds)")
    print("=" * 120)
    print(cg_df.to_string(index=False, float_format=lambda x: f"₹{x:,.0f}"))
    
    total_gain = cg_df["Gain/Loss"].sum()
    print(f"\n{'Total Unrealized Gains':>25}: {format_indian_currency(total_gain)}")
    print(f"{'Profitable Positions':>25}: {len(cg_df[cg_df['Gain/Loss'] > 0])}")
    print(f"{'Loss Positions':>25}: {len(cg_df[cg_df['Gain/Loss'] < 0])}")
else:
    print("No capital gains applicable investments found.")

# %%
# ─── Chart: Capital Gains Bar ────────────────────────────────────────────────
fig, ax = chart_capital_gains_summary(cg_df)
plt.show()

# %% [markdown]
# ## 9. Risk & Diversification Analysis

# %%
# ─── Risk Analysis ───────────────────────────────────────────────────────────
risk_df = risk_analysis(data)

if not risk_df.empty:
    print("⚖️ Risk Distribution")
    print("=" * 100)
    
    # Summary by risk level
    risk_summary = risk_df.groupby("Risk_Label").agg(
        Count=("ID", "count"),
        Total_Amount=("Amount", "sum"),
    ).reset_index()
    
    risk_order = ["Very Low", "Low", "Moderate", "High", "Very High"]
    risk_summary["Risk_Label"] = pd.Categorical(risk_summary["Risk_Label"], categories=risk_order, ordered=True)
    risk_summary = risk_summary.sort_values("Risk_Label")
    
    total = risk_summary["Total_Amount"].sum()
    risk_summary["% of Portfolio"] = (risk_summary["Total_Amount"] / total * 100).round(1)
    
    print(risk_summary.to_string(index=False, float_format=lambda x: f"₹{x:,.0f}"))
    
    # Collateral breakdown
    print("\n🛡️ Protection Type:")
    coll_summary = risk_df.groupby("Collateral")["Amount"].sum().reset_index()
    for _, row in coll_summary.iterrows():
        pct = row["Amount"] / total * 100
        print(f"  {row['Collateral']:<15}: {format_indian_currency(row['Amount']):>15} ({pct:.1f}%)")

# %%
# ─── Chart: Risk Heatmap ─────────────────────────────────────────────────────
fig, ax = chart_risk_heatmap(risk_df)
plt.show()

# %% [markdown]
# ## 10. Portfolio Composition Charts

# %%
# ─── Chart: Portfolio Allocation (Donut) ──────────────────────────────────────
fig, ax = chart_portfolio_allocation(data)
plt.show()

# %%
# ─── Chart: Institution Distribution ─────────────────────────────────────────
fig, ax = chart_institution_distribution(data)
plt.show()

# %%
# ─── Chart: Government vs Private ────────────────────────────────────────────
fig, ax = chart_govt_vs_private(data)
plt.show()

# %%
# ─── Chart: Bank vs Non-Bank ─────────────────────────────────────────────────
fig, ax = chart_bank_vs_nonbank(data)
plt.show()

# %%
# ─── Chart: Platform Distribution ────────────────────────────────────────────
fig, ax = chart_platform_distribution(data)
plt.show()

# %%
# ─── Chart: Interest Rate Comparison ─────────────────────────────────────────
fig, ax = chart_rate_comparison(data)
plt.show()

# %% [markdown]
# ## 11. Maturity & Cash Flow Analysis

# %%
# ─── Maturity Timeline Table ─────────────────────────────────────────────────
maturity_df = maturity_timeline(data)

if not maturity_df.empty:
    print("📅 Upcoming Maturities")
    print("=" * 120)
    print(maturity_df[[
        "ID", "Institution", "Type", "Principal", "Expected_Amount",
        "Interest_Earned", "Maturity_Date", "Days_to_Maturity", "Status",
        "Maturity_Instruction"
    ]].to_string(index=False, float_format=lambda x: f"₹{x:,.0f}"))
    
    # Maturity within next 12 months
    upcoming = maturity_df[maturity_df["Days_to_Maturity"].between(0, 365)]
    if not upcoming.empty:
        print(f"\n⏰ Maturing within 12 months: {len(upcoming)} investments worth "
              f"{format_indian_currency(upcoming['Expected_Amount'].sum())}")
else:
    print("No investments with fixed maturity dates.")

# %%
# ─── Chart: Maturity Timeline ────────────────────────────────────────────────
fig, ax = chart_maturity_timeline(data)
plt.show()

# %%
# ─── Chart: Lock-in Status ───────────────────────────────────────────────────
fig, ax = chart_lockin_status(data)
plt.show()

# %%
# ─── Chart: Monthly Cash Flow ────────────────────────────────────────────────
fig, ax = chart_monthly_cashflow(monthly_df)
plt.show()

# %% [markdown]
# ## 12. Growth Projections

# %%
# ─── Growth Projection (5 Years) ─────────────────────────────────────────────
projection_df = growth_projection(data, years_ahead=5)

if not projection_df.empty:
    print("🚀 Portfolio Growth Projection (Next 5 Years)")
    print("=" * 80)
    for _, row in projection_df.iterrows():
        growth = ((row["Total_Value"] / projection_df.iloc[0]["Total_Value"]) - 1) * 100
        print(f"  {int(row['Year'])} | "
              f"Principal: {format_indian_currency(row['Principal']):>15} | "
              f"Interest: {format_indian_currency(row['Total_Interest']):>15} | "
              f"Total: {format_indian_currency(row['Total_Value']):>15} | "
              f"Growth: {growth:>6.1f}%")

# %%
# ─── Chart: Growth Projection ────────────────────────────────────────────────
fig, ax = chart_growth_projection(projection_df)
plt.show()

# %% [markdown]
# ## 13. Indian Income Tax Reference
# 
# Quick reference for tax rates applicable in the selected FY.

# %%
# ─── Tax Reference Tables ────────────────────────────────────────────────────
print(f"📋 Income Tax Slabs — FY {SELECTED_FY}")
print()

# New Regime
print("🆕 NEW TAX REGIME (Default)")
print("-" * 50)
new_slabs = get_tax_slabs(SELECTED_FY, "new")
for lower, upper, rate in new_slabs:
    upper_str = format_indian_currency(upper) if upper != float('inf') else "Above"
    print(f"  {format_indian_currency(lower):>12} — {upper_str:>12}  →  {rate*100:.0f}%")

rebate = REBATE_87A.get(SELECTED_FY, {})
print(f"\n  Rebate u/s 87A: Up to {format_indian_currency(rebate.get('limit_new', 0))} → Zero tax")
print(f"  Standard Deduction: {format_indian_currency(DEDUCTIONS['standard_deduction_new'])}")

print()

# Old Regime
print("📜 OLD TAX REGIME")
print("-" * 50)
old_slabs = get_tax_slabs(SELECTED_FY, "old")
for lower, upper, rate in old_slabs:
    upper_str = format_indian_currency(upper) if upper != float('inf') else "Above"
    print(f"  {format_indian_currency(lower):>12} — {upper_str:>12}  →  {rate*100:.0f}%")

print()

# TDS Rates
print("💸 TDS Rates")
print("-" * 50)
print(f"  FD/RD (Bank):     10% above ₹{TDS_RATES['fd_rd_bank']['threshold_non_senior']:,} (₹{TDS_RATES['fd_rd_bank']['threshold_senior']:,} for seniors)")
print(f"  FD/RD (NBFC):     10% above ₹{TDS_RATES['fd_rd_nbfc']['threshold']:,}")
print(f"  Bond Interest:    10% above ₹{TDS_RATES['bond_interest']['threshold']:,}")
print(f"  Dividend:         10% above ₹{TDS_RATES['dividend']['threshold']:,}")

print()

# Capital Gains
print("📈 Capital Gains Tax")
print("-" * 50)
print(f"  Equity STCG:      {CAPITAL_GAINS_TAX['equity']['stcg_rate']*100:.0f}% (holding ≤ 12 months)")
print(f"  Equity LTCG:      {CAPITAL_GAINS_TAX['equity']['ltcg_rate']*100:.1f}% above ₹{CAPITAL_GAINS_TAX['equity']['ltcg_exemption']:,}")
print(f"  Debt MF STCG:     As per income slab (holding ≤ 24 months)")
print(f"  Debt MF LTCG:     {CAPITAL_GAINS_TAX['debt_mf']['ltcg_rate']*100:.1f}% without indexation")
print(f"  SGB at maturity:  Exempt from LTCG")

print()

# Deductions
print("🏷️ Key Deductions")
print("-" * 50)
print(f"  Section 80C:   Up to ₹{DEDUCTIONS['80C']:,} (ELSS, Tax Saver FD, PPF, LIC)")
print(f"  Section 80TTA: Up to ₹{DEDUCTIONS['80TTA']:,} (Savings interest - non-senior)")
print(f"  Section 80TTB: Up to ₹{DEDUCTIONS['80TTB']:,} (All interest - senior citizens)")
print(f"  Health & Education Cess: 4% on total tax")

# %% [markdown]
# ## 14. Consolidated Dashboard

# %%
# ─── Generate Full Dashboard ─────────────────────────────────────────────────
fig = generate_summary_dashboard(
    data, monthly_df, fy_summary_df, risk_df,
    returns_df, projection_df, cg_df, tds_df,
    fy=SELECTED_FY
)
plt.show()

# %% [markdown]
# ---
# 
# ## 📝 Notes & Instructions
# 
# ### How to Use
# 1. **Edit `investments.json`** to add/modify your actual investment data
# 2. **Change `SELECTED_FY`** in Section 5 to analyze different financial years
# 3. **Run all cells** (Ctrl+Shift+Enter in VS Code, or Shift+Enter cell-by-cell)
# 4. **Add salary/other income** in `investor_profile.salary_income_fy` for complete tax calculation
# 
# ### Data File Format
# - All dates must be in `YYYY-MM-DD` format
# - Investment types: `FD`, `RD`, `MF`, `Stocks`, `Bonds`, `Savings`
# - Set `exited: true` for redeemed/matured investments
# - Set `tds_waiver_applied: true` and `tds_waiver_fy` for Form 15G/15H filings
# 
# ### Offline Usage
# - All data is read from local `investments.json`
# - No internet connection required
# - Charts are generated using matplotlib (no external API calls)
# 
# ---
# *Generated on {date.today().strftime("%d %B %Y")} | FY {get_current_fy()} | Built with Python + matplotlib + pandas*
