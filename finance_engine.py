"""
finance_engine.py — Core Calculation Engine
=============================================
Pure Python + NumPy/Pandas calculations for:
- Interest (FD, RD, Bonds, Savings)
- Capital gains (Stocks, MFs)
- TDS deductions & waiver impact
- Portfolio analytics & projections
- Month-wise and FY-wise breakdowns
"""

import json
import math
from datetime import date, datetime, timedelta
from typing import Optional
from collections import defaultdict

import numpy as np
import pandas as pd

from tax_config import (
    get_fy_from_date, get_current_fy, get_fy_start_end, get_all_fys,
    parse_date, get_months_between, format_indian_currency,
    calculate_income_tax, get_tds_threshold, get_tds_rate,
    TDS_RATES, CAPITAL_GAINS_TAX, DEDUCTIONS, HEALTH_EDUCATION_CESS,
)


# ═════════════════════════════════════════════════════════════════════════════
# DATA LOADING & VALIDATION
# ═════════════════════════════════════════════════════════════════════════════

def load_investments(filepath: str = "investments.json") -> dict:
    """Load and parse the investments JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Parse dates and compute derived fields
    for inv in data["investments"]:
        inv["_date_of_investment"] = parse_date(inv.get("date_of_investment"))
        inv["_maturity_date"] = parse_date(inv.get("maturity_date"))
        inv["_exit_date"] = parse_date(inv.get("exit_date"))
        inv["_lockin_end_date"] = parse_date(inv.get("lockin_end_date"))
        
        # Compute effective end date
        if inv["exited"] and inv["_exit_date"]:
            inv["_effective_end"] = inv["_exit_date"]
        elif inv["_maturity_date"]:
            inv["_effective_end"] = inv["_maturity_date"]
        else:
            inv["_effective_end"] = date.today()  # ongoing (savings, stocks, MFs)
        
        # Compute total duration in days
        if inv["_date_of_investment"]:
            inv["_total_days"] = (inv["_effective_end"] - inv["_date_of_investment"]).days
        else:
            inv["_total_days"] = 0
        
        # Investment FY
        if inv["_date_of_investment"]:
            inv["_investment_fy"] = get_fy_from_date(inv["_date_of_investment"])
        else:
            inv["_investment_fy"] = None
    
    return data


def get_active_investments(data: dict) -> list:
    """Return only active (non-exited) investments."""
    return [inv for inv in data["investments"] if not inv["exited"]]


def get_investments_by_type(data: dict, inv_type: str) -> list:
    """Return investments of a specific type."""
    return [inv for inv in data["investments"] if inv["investment_type"] == inv_type]


def investments_to_dataframe(data: dict) -> pd.DataFrame:
    """Convert investments list to a pandas DataFrame for analysis."""
    records = []
    for inv in data["investments"]:
        record = {
            "ID": inv["id"],
            "Institution": inv["institution_name"],
            "Type": inv["investment_type"],
            "Sub Type": inv["sub_type"],
            "Rate (%)": inv["rate_of_interest"],
            "Principal (₹)": inv["principal_amount"],
            "Final Amount (₹)": inv.get("final_amount") or 0,
            "Payout": inv["payout_type"],
            "Bank": "Yes" if inv["is_bank"] else "No",
            "Govt": "Yes" if inv["is_government"] else "No",
            "Rating": inv["credit_rating"],
            "Collateral": inv["collateral_type"],
            "Platform": inv["platform"],
            "Date Invested": inv["date_of_investment"],
            "Maturity Date": inv.get("maturity_date") or "Ongoing",
            "Lock-in": "Yes" if inv["has_lockin"] else "No",
            "Exited": "Yes" if inv["exited"] else "No",
            "TDS Waiver": "Yes" if inv["tds_waiver_applied"] else "No",
            "Nominee": inv["nominee_name"],
            "Units": inv.get("units"),
            "NAV/Price": inv.get("nav_or_price"),
            "Method": inv["investment_method"],
            "Notes": inv.get("notes", ""),
        }
        records.append(record)
    return pd.DataFrame(records)


# ═════════════════════════════════════════════════════════════════════════════
# INTEREST CALCULATIONS
# ═════════════════════════════════════════════════════════════════════════════

def calculate_fd_interest(principal: float, rate: float, days: int,
                          compounding: str = "quarterly") -> dict:
    """
    Calculate Fixed Deposit interest.
    Compounding: quarterly (default for Indian banks), monthly, half_yearly, annual.
    """
    n_map = {"monthly": 12, "quarterly": 4, "half_yearly": 2, "annual": 1}
    n = n_map.get(compounding, 4)
    years = days / 365.25
    
    # A = P(1 + r/n)^(nt)
    amount = principal * (1 + (rate / 100) / n) ** (n * years)
    interest = amount - principal
    
    return {
        "principal": principal,
        "rate": rate,
        "days": days,
        "years": round(years, 2),
        "compounding": compounding,
        "maturity_amount": round(amount, 2),
        "total_interest": round(interest, 2),
    }


def calculate_rd_interest(monthly_installment: float, rate: float, months: int) -> dict:
    """
    Calculate Recurring Deposit interest.
    Each installment earns compound interest for remaining months.
    """
    quarterly_rate = rate / 400  # r/4 for quarterly compounding
    total_deposited = monthly_installment * months
    
    # RD maturity formula (quarterly compounding)
    maturity_amount = 0
    for i in range(months):
        remaining_months = months - i
        remaining_quarters = remaining_months / 3
        maturity_amount += monthly_installment * (1 + quarterly_rate) ** (remaining_quarters * 1)
    
    # Simpler approximation for validation
    interest = maturity_amount - total_deposited
    
    return {
        "monthly_installment": monthly_installment,
        "total_months": months,
        "total_deposited": total_deposited,
        "rate": rate,
        "maturity_amount": round(maturity_amount, 2),
        "total_interest": round(interest, 2),
    }


def calculate_bond_interest(principal: float, rate: float, payout_type: str,
                            start_date: date, end_date: date) -> dict:
    """Calculate bond coupon/interest payments."""
    days = (end_date - start_date).days
    years = days / 365.25
    
    if payout_type == "half_yearly":
        periods = int(years * 2)
        per_period = principal * (rate / 100) / 2
        total_interest = per_period * periods
    elif payout_type == "annual":
        periods = int(years)
        per_period = principal * (rate / 100)
        total_interest = per_period * periods
    elif payout_type == "quarterly":
        periods = int(years * 4)
        per_period = principal * (rate / 100) / 4
        total_interest = per_period * periods
    else:
        total_interest = principal * (rate / 100) * years
        periods = 1
        per_period = total_interest
    
    return {
        "principal": principal,
        "rate": rate,
        "payout_type": payout_type,
        "total_periods": periods,
        "per_period_interest": round(per_period, 2),
        "total_interest": round(total_interest, 2),
        "total_days": days,
    }


def calculate_savings_interest(avg_balance: float, rate: float, year: int = 1) -> dict:
    """Calculate savings account interest (quarterly compounding on daily avg balance)."""
    quarterly_interest = avg_balance * (rate / 100) / 4
    annual_interest = quarterly_interest * 4
    
    return {
        "avg_balance": avg_balance,
        "rate": rate,
        "quarterly_interest": round(quarterly_interest, 2),
        "annual_interest": round(annual_interest, 2),
    }


# ═════════════════════════════════════════════════════════════════════════════
# MONTH-WISE INTEREST SCHEDULE
# ═════════════════════════════════════════════════════════════════════════════

def generate_monthly_interest_schedule(inv: dict) -> pd.DataFrame:
    """
    Generate month-by-month interest earned for an investment.
    Returns a DataFrame with columns: Month, Year, FY, Interest, Cumulative_Interest.
    """
    start = inv["_date_of_investment"]
    end = inv["_effective_end"]
    
    if not start:
        return pd.DataFrame()
    
    inv_type = inv["investment_type"]
    rate = inv["rate_of_interest"]
    principal = inv["principal_amount"]
    
    records = []
    current = date(start.year, start.month, 1)
    end_month = date(end.year, end.month, 1)
    cumulative = 0
    
    while current <= end_month:
        # Days in this month that overlap with investment period
        month_start = max(current, start)
        next_month = date(current.year + (current.month // 12), 
                         (current.month % 12) + 1, 1)
        month_end = min(next_month - timedelta(days=1), end)
        
        if month_start > month_end:
            current = next_month
            continue
        
        days_in_month = (month_end - month_start).days + 1
        
        # Calculate interest for this month
        if inv_type in ("FD", "Bonds"):
            # Simple interest per day for monthly breakdown
            daily_rate = rate / 100 / 365.25
            monthly_interest = principal * daily_rate * days_in_month
        elif inv_type == "RD":
            # RD: principal grows each month
            months_elapsed = get_months_between(start, current)
            rd_principal = inv.get("minimum_amount", 10000) * (months_elapsed + 1)
            daily_rate = rate / 100 / 365.25
            monthly_interest = rd_principal * daily_rate * days_in_month
        elif inv_type == "Savings":
            daily_rate = rate / 100 / 365.25
            monthly_interest = principal * daily_rate * days_in_month
        elif inv_type in ("MF", "Stocks"):
            # For MF/Stocks, use annualized return rate for estimation
            if rate > 0:
                daily_rate = rate / 100 / 365.25
                monthly_interest = principal * daily_rate * days_in_month
            else:
                monthly_interest = 0
        else:
            monthly_interest = 0
        
        cumulative += monthly_interest
        fy = get_fy_from_date(current)
        
        records.append({
            "Month": current.strftime("%b"),
            "Year": current.year,
            "Month_Num": current.month,
            "FY": fy,
            "Date": current,
            "Days": days_in_month,
            "Interest": round(monthly_interest, 2),
            "Cumulative_Interest": round(cumulative, 2),
            "Investment_ID": inv["id"],
            "Investment_Type": inv_type,
            "Institution": inv["institution_name"],
        })
        
        current = next_month
    
    return pd.DataFrame(records)


def generate_all_monthly_schedules(data: dict) -> pd.DataFrame:
    """Generate monthly interest schedules for all investments combined."""
    frames = []
    for inv in data["investments"]:
        schedule = generate_monthly_interest_schedule(inv)
        if not schedule.empty:
            frames.append(schedule)
    
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


# ═════════════════════════════════════════════════════════════════════════════
# FY-WISE CALCULATIONS
# ═════════════════════════════════════════════════════════════════════════════

def calculate_fy_interest(inv: dict, fy: str) -> float:
    """Calculate interest earned by an investment in a specific FY."""
    fy_start, fy_end = get_fy_start_end(fy)
    start = inv["_date_of_investment"]
    end = inv["_effective_end"]
    
    if not start or start > fy_end or end < fy_start:
        return 0.0
    
    overlap_start = max(start, fy_start)
    overlap_end = min(end, fy_end)
    overlap_days = (overlap_end - overlap_start).days + 1
    
    if overlap_days <= 0:
        return 0.0
    
    rate = inv["rate_of_interest"]
    principal = inv["principal_amount"]
    inv_type = inv["investment_type"]
    
    if inv_type in ("FD", "Bonds", "Savings"):
        interest = principal * (rate / 100) * overlap_days / 365.25
    elif inv_type == "RD":
        # Average principal during FY
        months_from_start_to_fy = max(0, get_months_between(start, overlap_start))
        months_in_fy = max(1, get_months_between(overlap_start, overlap_end))
        installment = inv.get("minimum_amount", principal / 12)
        avg_principal = installment * (months_from_start_to_fy + months_in_fy / 2)
        interest = avg_principal * (rate / 100) * overlap_days / 365.25
    elif inv_type in ("MF", "Stocks"):
        if rate > 0:
            interest = principal * (rate / 100) * overlap_days / 365.25
        else:
            interest = 0
    else:
        interest = 0
    
    return round(interest, 2)


def calculate_fy_wise_summary(data: dict) -> pd.DataFrame:
    """
    Calculate FY-wise summary for all investments.
    Returns: FY, Total_Principal, Interest_Earned, TDS_Deducted, Net_Interest, Cumulative_Returns
    """
    all_fys = get_all_fys("2023-24")
    records = []
    cumulative_interest = 0
    total_principal = 0
    
    for fy in all_fys:
        fy_start, fy_end = get_fy_start_end(fy)
        fy_interest = 0
        fy_tds = 0
        fy_principal = 0
        
        # Group interest by institution for TDS threshold calculation
        institution_interest = defaultdict(float)
        institution_details = {}
        
        for inv in data["investments"]:
            interest = calculate_fy_interest(inv, fy)
            fy_interest += interest
            
            # Track for TDS
            inst_key = (inv["institution_name"], inv["investment_type"])
            institution_interest[inst_key] += interest
            institution_details[inst_key] = {
                "is_bank": inv["is_bank"],
                "type": inv["investment_type"],
                "tds_waiver": inv["tds_waiver_applied"],
                "tds_waiver_fy": inv.get("tds_waiver_fy"),
            }
            
            # Count principal invested in this FY
            if inv["_date_of_investment"] and fy_start <= inv["_date_of_investment"] <= fy_end:
                fy_principal += inv["principal_amount"]
        
        # Calculate TDS
        is_senior = data.get("investor_profile", {}).get("is_senior_citizen", False)
        for inst_key, interest in institution_interest.items():
            details = institution_details[inst_key]
            
            # Skip if TDS waiver applied for this FY
            if details["tds_waiver"] and details.get("tds_waiver_fy") == fy:
                continue
            
            threshold = get_tds_threshold(details["type"], details["is_bank"], is_senior)
            if interest > threshold:
                tds_rate = get_tds_rate(details["type"], details["is_bank"])
                fy_tds += interest * tds_rate
        
        total_principal += fy_principal
        cumulative_interest += fy_interest
        
        records.append({
            "FY": fy,
            "New_Principal_Invested": round(fy_principal, 2),
            "Cumulative_Principal": round(total_principal, 2),
            "Interest_Earned": round(fy_interest, 2),
            "TDS_Deducted": round(fy_tds, 2),
            "Net_Interest": round(fy_interest - fy_tds, 2),
            "Cumulative_Interest": round(cumulative_interest, 2),
            "Total_Value": round(total_principal + cumulative_interest, 2),
        })
    
    return pd.DataFrame(records)


# ═════════════════════════════════════════════════════════════════════════════
# TDS CALCULATIONS
# ═════════════════════════════════════════════════════════════════════════════

def calculate_tds_per_investment(data: dict, fy: str) -> pd.DataFrame:
    """
    Calculate TDS deducted per investment for a specific FY.
    Considers institution-level thresholds and TDS waivers.
    """
    is_senior = data.get("investor_profile", {}).get("is_senior_citizen", False)
    records = []
    
    for inv in data["investments"]:
        interest = calculate_fy_interest(inv, fy)
        if interest <= 0:
            continue
        
        threshold = get_tds_threshold(inv["investment_type"], inv["is_bank"], is_senior)
        tds_rate = get_tds_rate(inv["investment_type"], inv["is_bank"])
        
        # Check TDS waiver
        waiver_applied = inv["tds_waiver_applied"] and inv.get("tds_waiver_fy") == fy
        
        if waiver_applied:
            tds_deducted = 0
            tds_status = "Waiver Applied (15G/15H)"
        elif interest > threshold and inv["investment_type"] not in ("MF", "Stocks"):
            tds_deducted = interest * tds_rate
            tds_status = f"TDS @ {tds_rate*100:.0f}%"
        else:
            tds_deducted = 0
            tds_status = f"Below threshold (₹{threshold:,.0f})"
        
        records.append({
            "ID": inv["id"],
            "Institution": inv["institution_name"],
            "Type": inv["investment_type"],
            "Interest_Earned": round(interest, 2),
            "TDS_Threshold": threshold,
            "TDS_Rate": f"{tds_rate*100:.0f}%",
            "TDS_Deducted": round(tds_deducted, 2),
            "Net_Interest": round(interest - tds_deducted, 2),
            "TDS_Status": tds_status,
            "Waiver_Applied": waiver_applied,
        })
    
    return pd.DataFrame(records)


def calculate_tds_waiver_recommendations(data: dict) -> pd.DataFrame:
    """
    Recommend which investments should file Form 15G/15H for upcoming FYs.
    """
    upcoming_fys = get_all_fys(get_current_fy())
    is_senior = data.get("investor_profile", {}).get("is_senior_citizen", False)
    records = []
    
    for fy in upcoming_fys:
        for inv in data["investments"]:
            if inv["exited"]:
                continue
            
            interest = calculate_fy_interest(inv, fy)
            threshold = get_tds_threshold(inv["investment_type"], inv["is_bank"], is_senior)
            
            if interest > threshold and inv["investment_type"] in ("FD", "RD"):
                already_filed = inv["tds_waiver_applied"] and inv.get("tds_waiver_fy") == fy
                tds_rate = get_tds_rate(inv["investment_type"], inv["is_bank"])
                potential_tds = interest * tds_rate
                
                records.append({
                    "FY": fy,
                    "ID": inv["id"],
                    "Institution": inv["institution_name"],
                    "Type": inv["investment_type"],
                    "Expected_Interest": round(interest, 2),
                    "Potential_TDS": round(potential_tds, 2),
                    "Form": "15H" if is_senior else "15G",
                    "Already_Filed": "Yes" if already_filed else "No",
                    "Action": "Filed" if already_filed else "File before FY start",
                    "Filing_Deadline": f"Before April 1 of FY {fy}",
                })
    
    return pd.DataFrame(records)


# ═════════════════════════════════════════════════════════════════════════════
# CAPITAL GAINS
# ═════════════════════════════════════════════════════════════════════════════

def calculate_capital_gains(inv: dict, current_value: Optional[float] = None) -> dict:
    """
    Calculate capital gains (STCG/LTCG) for stocks, MFs, bonds.
    Uses final_amount as current/exit value if current_value not provided.
    """
    if inv["investment_type"] not in ("Stocks", "MF", "Bonds"):
        return {"applicable": False}
    
    purchase_value = inv["principal_amount"]
    exit_value = current_value or inv.get("final_amount") or purchase_value
    gain = exit_value - purchase_value
    
    start_date = inv["_date_of_investment"]
    end_date = inv["_exit_date"] or date.today()
    holding_months = get_months_between(start_date, end_date)
    
    # Determine asset category
    if inv["investment_type"] == "Stocks":
        category = "equity"
    elif inv["investment_type"] == "MF":
        sub = inv.get("sub_type", "").lower()
        if "debt" in sub or "liquid" in sub or "short duration" in sub:
            category = "debt_mf"
        else:
            category = "equity_mf"
    elif inv["investment_type"] == "Bonds":
        if "gold" in inv.get("sub_type", "").lower() or "sgb" in inv.get("sub_type", "").lower():
            category = "gold_sgb"
        else:
            category = "bonds"
    else:
        category = "equity"
    
    cg_config = CAPITAL_GAINS_TAX.get(category, CAPITAL_GAINS_TAX["equity"])
    threshold_months = cg_config["holding_period_months"]
    
    is_ltcg = holding_months > threshold_months
    
    if is_ltcg:
        exemption = cg_config.get("ltcg_exemption", 0)
        taxable_gain = max(0, gain - exemption)
        rate = cg_config["ltcg_rate"]
        if rate == "slab":
            tax = None  # Will be calculated based on income slab
            rate_display = "As per slab"
        else:
            tax = taxable_gain * rate
            rate_display = f"{rate*100:.1f}%"
        gain_type = "LTCG"
    else:
        taxable_gain = max(0, gain)
        rate = cg_config["stcg_rate"]
        if rate == "slab":
            tax = None
            rate_display = "As per slab"
        else:
            tax = taxable_gain * rate
            rate_display = f"{rate*100:.1f}%"
        gain_type = "STCG"
    
    # Check maturity exemption (SGB)
    maturity_exempt = cg_config.get("maturity_exempt", False)
    if maturity_exempt and inv["_maturity_date"] and inv["_exit_date"] == inv["_maturity_date"]:
        tax = 0
        rate_display = "Exempt (held to maturity)"
    
    return {
        "applicable": True,
        "category": category,
        "purchase_value": purchase_value,
        "current_value": exit_value,
        "gain_loss": round(gain, 2),
        "holding_months": holding_months,
        "gain_type": gain_type,
        "taxable_gain": round(taxable_gain, 2),
        "tax_rate": rate_display,
        "estimated_tax": round(tax, 2) if tax is not None else "Slab-based",
        "is_profit": gain > 0,
    }


def calculate_all_capital_gains(data: dict) -> pd.DataFrame:
    """Calculate capital gains for all applicable investments."""
    records = []
    for inv in data["investments"]:
        cg = calculate_capital_gains(inv)
        if cg["applicable"]:
            records.append({
                "ID": inv["id"],
                "Institution": inv["institution_name"],
                "Type": inv["investment_type"],
                "Sub Type": inv["sub_type"],
                "Purchase Value": cg["purchase_value"],
                "Current Value": cg["current_value"],
                "Gain/Loss": cg["gain_loss"],
                "Holding (months)": cg["holding_months"],
                "Gain Type": cg["gain_type"],
                "Taxable Gain": cg["taxable_gain"],
                "Tax Rate": cg["tax_rate"],
                "Est. Tax": cg["estimated_tax"],
            })
    return pd.DataFrame(records)


# ═════════════════════════════════════════════════════════════════════════════
# PORTFOLIO ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════

def portfolio_summary(data: dict) -> dict:
    """Generate overall portfolio summary."""
    investments = data["investments"]
    active = [i for i in investments if not i["exited"]]
    
    total_invested = sum(i["principal_amount"] for i in investments)
    active_invested = sum(i["principal_amount"] for i in active)
    
    total_current_value = sum(i.get("final_amount") or i["principal_amount"] for i in active)
    
    # Calculate total interest earned till date
    current_fy = get_current_fy()
    all_fys = get_all_fys("2023-24", current_fy)
    total_interest = 0
    for inv in investments:
        for fy in all_fys:
            total_interest += calculate_fy_interest(inv, fy)
    
    total_returns = total_current_value + total_interest - active_invested
    returns_pct = (total_returns / active_invested * 100) if active_invested > 0 else 0
    
    # Type-wise breakdown
    type_breakdown = defaultdict(lambda: {"count": 0, "invested": 0, "current": 0})
    for inv in active:
        t = inv["investment_type"]
        type_breakdown[t]["count"] += 1
        type_breakdown[t]["invested"] += inv["principal_amount"]
        type_breakdown[t]["current"] += inv.get("final_amount") or inv["principal_amount"]
    
    # Platform breakdown
    platform_breakdown = defaultdict(lambda: {"count": 0, "invested": 0})
    for inv in active:
        p = inv["platform"]
        platform_breakdown[p]["count"] += 1
        platform_breakdown[p]["invested"] += inv["principal_amount"]
    
    return {
        "total_investments": len(investments),
        "active_investments": len(active),
        "exited_investments": len(investments) - len(active),
        "total_invested": round(total_invested, 2),
        "active_invested": round(active_invested, 2),
        "total_current_value": round(total_current_value, 2),
        "total_interest_earned": round(total_interest, 2),
        "total_returns": round(total_returns, 2),
        "returns_percentage": round(returns_pct, 2),
        "type_breakdown": dict(type_breakdown),
        "platform_breakdown": dict(platform_breakdown),
    }


def risk_analysis(data: dict) -> pd.DataFrame:
    """Analyze risk distribution of portfolio."""
    records = []
    for inv in data["investments"]:
        if inv["exited"]:
            continue
        
        # Risk score (1-5, 1=safest)
        rating = inv.get("credit_rating", "N/A")
        if rating == "Sovereign":
            risk_score = 1
            risk_label = "Very Low"
        elif rating in ("AAA", "CRISIL AAA"):
            risk_score = 2
            risk_label = "Low"
        elif rating in ("AA+", "AA"):
            risk_score = 3
            risk_label = "Moderate"
        elif rating in ("A+", "A", "BBB"):
            risk_score = 4
            risk_label = "High"
        elif rating == "N/A" and inv["investment_type"] in ("Stocks", "MF"):
            risk_score = 4 if "Small" in inv.get("sub_type", "") else 3
            risk_label = "High" if risk_score == 4 else "Moderate"
        else:
            risk_score = 5
            risk_label = "Very High"
        
        # Liquidity
        if inv["has_lockin"]:
            liquidity = "Locked"
        elif inv["investment_type"] in ("Savings", "Stocks", "MF"):
            liquidity = "High"
        elif inv["investment_type"] in ("FD", "RD"):
            liquidity = "Medium (penalty)"
        else:
            liquidity = "Low"
        
        records.append({
            "ID": inv["id"],
            "Institution": inv["institution_name"],
            "Type": inv["investment_type"],
            "Amount": inv["principal_amount"],
            "Rating": rating,
            "Risk_Score": risk_score,
            "Risk_Label": risk_label,
            "Govt_Backed": "Yes" if inv["is_government"] else "No",
            "Collateral": inv["collateral_type"],
            "Liquidity": liquidity,
            "Lock_in": "Yes" if inv["has_lockin"] else "No",
        })
    
    return pd.DataFrame(records)


def maturity_timeline(data: dict) -> pd.DataFrame:
    """List upcoming maturities sorted by date."""
    records = []
    today = date.today()
    
    for inv in data["investments"]:
        if inv["exited"]:
            continue
        
        mat_date = inv["_maturity_date"]
        if mat_date is None:
            continue
        
        days_to_maturity = (mat_date - today).days
        
        records.append({
            "ID": inv["id"],
            "Institution": inv["institution_name"],
            "Type": inv["investment_type"],
            "Principal": inv["principal_amount"],
            "Expected_Amount": inv.get("final_amount") or inv["principal_amount"],
            "Interest_Earned": (inv.get("final_amount") or inv["principal_amount"]) - inv["principal_amount"],
            "Maturity_Date": mat_date.strftime("%Y-%m-%d"),
            "Days_to_Maturity": days_to_maturity,
            "Status": "Matured" if days_to_maturity <= 0 else (
                "< 1 Month" if days_to_maturity < 30 else (
                    "< 3 Months" if days_to_maturity < 90 else (
                        "< 1 Year" if days_to_maturity < 365 else "1+ Year"
                    )
                )
            ),
            "Maturity_Instruction": inv["maturity_instruction"],
            "Withdrawal_Bank": inv["withdrawal_bank"],
            "Lock_in_End": inv.get("lockin_end_date") or "N/A",
        })
    
    if records:
        df = pd.DataFrame(records)
        df = df.sort_values("Days_to_Maturity")
        return df
    return pd.DataFrame()


def growth_projection(data: dict, years_ahead: int = 5) -> pd.DataFrame:
    """Project portfolio growth for the next N years."""
    today = date.today()
    active = [i for i in data["investments"] if not i["exited"]]
    
    records = []
    
    for year_offset in range(years_ahead + 1):
        target_date = date(today.year + year_offset, today.month, min(today.day, 28))
        total_value = 0
        total_interest = 0
        
        for inv in active:
            start = inv["_date_of_investment"]
            if not start:
                continue
            
            days = (target_date - start).days
            if days < 0:
                continue
            
            rate = inv["rate_of_interest"]
            principal = inv["principal_amount"]
            inv_type = inv["investment_type"]
            
            # Project value
            if inv_type in ("FD",):
                years_elapsed = days / 365.25
                value = principal * (1 + rate / 100 / 4) ** (4 * years_elapsed)
            elif inv_type in ("RD",):
                months = days / 30.44
                installment = inv.get("minimum_amount", principal / 12)
                value = installment * months + (installment * months * rate / 100 * months / 24)
            elif inv_type in ("MF", "Stocks"):
                years_elapsed = days / 365.25
                value = principal * (1 + rate / 100) ** years_elapsed
            elif inv_type == "Bonds":
                years_elapsed = days / 365.25
                interest = principal * rate / 100 * years_elapsed
                value = principal + interest
            elif inv_type == "Savings":
                interest = principal * rate / 100 * (days / 365.25)
                value = principal + interest
            else:
                value = principal
            
            total_value += value
            total_interest += value - principal
        
        records.append({
            "Year": target_date.year,
            "Date": target_date,
            "Total_Value": round(total_value, 2),
            "Total_Interest": round(total_interest, 2),
            "Principal": round(total_value - total_interest, 2),
        })
    
    return pd.DataFrame(records)


# ═════════════════════════════════════════════════════════════════════════════
# TAX LIABILITY
# ═════════════════════════════════════════════════════════════════════════════

def calculate_total_tax_liability(data: dict, fy: str) -> dict:
    """
    Calculate total tax liability for a FY considering:
    - Interest income (FD, RD, Bonds, Savings)
    - Capital gains (Stocks, MFs)
    - Salary/Other income
    - TDS already deducted
    - Deductions (80C, 80TTA)
    """
    profile = data.get("investor_profile", {})
    is_senior = profile.get("is_senior_citizen", False)
    salary = profile.get("salary_income_fy", {}).get(fy, 0)
    other_income = profile.get("other_income_fy", {}).get(fy, 0)
    
    # Calculate interest income
    total_interest = 0
    savings_interest = 0
    fd_rd_interest = 0
    bond_interest = 0
    
    for inv in data["investments"]:
        interest = calculate_fy_interest(inv, fy)
        total_interest += interest
        
        if inv["investment_type"] == "Savings":
            savings_interest += interest
        elif inv["investment_type"] in ("FD", "RD"):
            fd_rd_interest += interest
        elif inv["investment_type"] == "Bonds":
            bond_interest += interest
    
    # Capital gains
    cg_df = calculate_all_capital_gains(data)
    total_stcg = 0
    total_ltcg = 0
    if not cg_df.empty:
        stcg_rows = cg_df[cg_df["Gain Type"] == "STCG"]
        ltcg_rows = cg_df[cg_df["Gain Type"] == "LTCG"]
        total_stcg = stcg_rows["Taxable Gain"].sum() if not stcg_rows.empty else 0
        total_ltcg = ltcg_rows["Taxable Gain"].sum() if not ltcg_rows.empty else 0
    
    # Deductions
    deduction_80tta = min(savings_interest, DEDUCTIONS["80TTB" if is_senior else "80TTA"])
    deduction_80c = 0  # Will be calculated from tax saver FDs, ELSS
    for inv in data["investments"]:
        if inv.get("sub_type", "").lower() in ("tax saver fd (5y)", "elss (tax saver)"):
            deduction_80c += min(inv["principal_amount"], DEDUCTIONS["80C"])
    deduction_80c = min(deduction_80c, DEDUCTIONS["80C"])
    
    # Gross total income (excluding special rate capital gains)
    gross_income = salary + other_income + total_interest - deduction_80tta
    
    # Taxable income under normal provisions
    taxable_income = max(0, gross_income - deduction_80c)
    
    # Calculate tax on normal income
    tax_result = calculate_income_tax(taxable_income, fy, "new")
    
    # Tax on capital gains (separate rates)
    stcg_tax = total_stcg * 0.20  # 20% for equity
    ltcg_tax = total_ltcg * 0.125  # 12.5% for equity
    
    # Total TDS already deducted
    tds_df = calculate_tds_per_investment(data, fy)
    total_tds_deducted = tds_df["TDS_Deducted"].sum() if not tds_df.empty else 0
    
    # Net tax payable/refundable
    total_tax = tax_result["net_tax_payable"] + stcg_tax + ltcg_tax
    total_tax_with_cess = total_tax  # cess already included in tax_result
    net_payable = total_tax_with_cess - total_tds_deducted
    
    return {
        "fy": fy,
        "salary_income": salary,
        "other_income": other_income,
        "interest_income": round(total_interest, 2),
        "savings_interest": round(savings_interest, 2),
        "fd_rd_interest": round(fd_rd_interest, 2),
        "bond_interest": round(bond_interest, 2),
        "total_stcg": round(total_stcg, 2),
        "total_ltcg": round(total_ltcg, 2),
        "deduction_80tta": round(deduction_80tta, 2),
        "deduction_80c": round(deduction_80c, 2),
        "gross_income": round(gross_income, 2),
        "taxable_income": round(taxable_income, 2),
        "income_tax": tax_result,
        "stcg_tax": round(stcg_tax, 2),
        "ltcg_tax": round(ltcg_tax, 2),
        "total_tax_liability": round(total_tax_with_cess, 2),
        "total_tds_deducted": round(total_tds_deducted, 2),
        "net_tax_payable": round(net_payable, 2),
        "refund_due": round(-net_payable, 2) if net_payable < 0 else 0,
        "balance_tax_due": round(net_payable, 2) if net_payable > 0 else 0,
    }


# ═════════════════════════════════════════════════════════════════════════════
# YEAR-WISE RETURNS BREAKDOWN
# ═════════════════════════════════════════════════════════════════════════════

def year_wise_returns_table(data: dict) -> pd.DataFrame:
    """
    Comprehensive year-wise table:
    Principal + Interest that year = Total till now + Amount will earn till final = Final total
    """
    all_fys = get_all_fys("2023-24")
    active = [i for i in data["investments"] if not i["exited"]]
    
    cumulative_principal = 0
    cumulative_interest = 0
    records = []
    
    for fy in all_fys:
        fy_start, fy_end = get_fy_start_end(fy)
        
        # New principal invested this FY
        fy_principal = sum(
            inv["principal_amount"] for inv in data["investments"]
            if inv["_date_of_investment"] and fy_start <= inv["_date_of_investment"] <= fy_end
        )
        
        # Interest earned this FY
        fy_interest = sum(calculate_fy_interest(inv, fy) for inv in data["investments"])
        
        cumulative_principal += fy_principal
        cumulative_interest += fy_interest
        
        # Expected future returns from active investments
        future_interest = 0
        for inv in active:
            if inv["_maturity_date"] and inv["_maturity_date"] > fy_end:
                remaining_days = (inv["_maturity_date"] - fy_end).days
                future_interest += inv["principal_amount"] * (inv["rate_of_interest"] / 100) * remaining_days / 365.25
        
        final_expected = cumulative_principal + cumulative_interest + future_interest
        
        records.append({
            "FY": fy,
            "New_Principal": round(fy_principal, 2),
            "Interest_This_FY": round(fy_interest, 2),
            "Total_This_FY": round(fy_principal + fy_interest, 2),
            "Cumulative_Principal": round(cumulative_principal, 2),
            "Cumulative_Interest": round(cumulative_interest, 2),
            "Total_Till_Now": round(cumulative_principal + cumulative_interest, 2),
            "Remaining_Expected_Interest": round(future_interest, 2),
            "Final_Expected_Total": round(final_expected, 2),
        })
    
    return pd.DataFrame(records)
