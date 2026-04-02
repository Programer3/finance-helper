"""
tax_config.py — Indian Tax Rules Engine
========================================
Contains income tax slabs (Old & New Regime), TDS rates, surcharge,
cess, deduction limits, and helper functions for FY calculations.

All rates are as per Indian Income Tax Act and Finance Acts.
Supports FY 2023-24 through FY 2026-27.
"""

from datetime import date, datetime
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# INCOME TAX SLABS — NEW TAX REGIME (Default since FY 2023-24)
# ─────────────────────────────────────────────────────────────────────────────

NEW_REGIME_SLABS = {
    # FY 2023-24 (AY 2024-25)
    "2023-24": [
        (0,       300000,  0.00),
        (300000,  600000,  0.05),
        (600000,  900000,  0.10),
        (900000,  1200000, 0.15),
        (1200000, 1500000, 0.20),
        (1500000, float('inf'), 0.30),
    ],
    # FY 2024-25 (AY 2025-26) — same as 2023-24
    "2024-25": [
        (0,       300000,  0.00),
        (300000,  700000,  0.05),
        (700000,  1000000, 0.10),
        (1000000, 1200000, 0.15),
        (1200000, 1500000, 0.20),
        (1500000, float('inf'), 0.30),
    ],
    # FY 2025-26 (AY 2026-27) — Budget 2025 revised slabs
    "2025-26": [
        (0,       400000,  0.00),
        (400000,  800000,  0.05),
        (800000,  1200000, 0.10),
        (1200000, 1600000, 0.15),
        (1600000, 2000000, 0.20),
        (2000000, 2400000, 0.25),
        (2400000, float('inf'), 0.30),
    ],
    # FY 2026-27 (AY 2027-28) — same as 2025-26 (no changes announced)
    "2026-27": [
        (0,       400000,  0.00),
        (400000,  800000,  0.05),
        (800000,  1200000, 0.10),
        (1200000, 1600000, 0.15),
        (1600000, 2000000, 0.20),
        (2000000, 2400000, 0.25),
        (2400000, float('inf'), 0.30),
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# INCOME TAX SLABS — OLD TAX REGIME
# ─────────────────────────────────────────────────────────────────────────────

OLD_REGIME_SLABS = {
    "2023-24": [
        (0,       250000,  0.00),
        (250000,  500000,  0.05),
        (500000,  1000000, 0.10),   # actually 20% in old regime
        (1000000, float('inf'), 0.30),
    ],
    "2024-25": [
        (0,       250000,  0.00),
        (250000,  500000,  0.05),
        (500000,  1000000, 0.20),
        (1000000, float('inf'), 0.30),
    ],
    "2025-26": [
        (0,       250000,  0.00),
        (250000,  500000,  0.05),
        (500000,  1000000, 0.20),
        (1000000, float('inf'), 0.30),
    ],
    "2026-27": [
        (0,       250000,  0.00),
        (250000,  500000,  0.05),
        (500000,  1000000, 0.20),
        (1000000, float('inf'), 0.30),
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# TDS RATES
# ─────────────────────────────────────────────────────────────────────────────

TDS_RATES = {
    # Section 194A — Interest on FD/RD from banks
    "fd_rd_bank": {
        "rate": 0.10,                    # 10% if PAN provided
        "rate_no_pan": 0.20,             # 20% if PAN not provided
        "threshold_non_senior": 50000,   # Rs 50,000 per FY per bank (raised from 40K from FY 2025-26)
        "threshold_senior": 100000,      # Rs 1,00,000 per FY per bank
    },
    # Section 194A — Interest from NBFC/Corporate deposits
    "fd_rd_nbfc": {
        "rate": 0.10,
        "rate_no_pan": 0.20,
        "threshold": 5000,              # Rs 5,000 per FY
    },
    # Section 193 — Interest on Bonds/Debentures
    "bond_interest": {
        "rate": 0.10,
        "rate_no_pan": 0.20,
        "threshold": 5000,
    },
    # Section 194 — Dividends
    "dividend": {
        "rate": 0.10,
        "rate_no_pan": 0.20,
        "threshold": 5000,
    },
    # Section 194K — Mutual Fund income (dividend)
    "mf_dividend": {
        "rate": 0.10,
        "rate_no_pan": 0.20,
        "threshold": 5000,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# CAPITAL GAINS TAX RATES (Post July 2024 Budget)
# ─────────────────────────────────────────────────────────────────────────────

CAPITAL_GAINS_TAX = {
    "equity": {
        "stcg_rate": 0.20,                   # 20% STCG (was 15% before Budget 2024)
        "ltcg_rate": 0.125,                   # 12.5% LTCG (was 10% before Budget 2024)
        "ltcg_exemption": 125000,             # Rs 1.25 lakh annual exemption
        "holding_period_months": 12,          # > 12 months = LTCG
    },
    "equity_mf": {
        "stcg_rate": 0.20,
        "ltcg_rate": 0.125,
        "ltcg_exemption": 125000,
        "holding_period_months": 12,
    },
    "debt_mf": {
        "stcg_rate": "slab",                  # Taxed as per income slab
        "ltcg_rate": 0.125,                   # 12.5% without indexation
        "ltcg_exemption": 0,
        "holding_period_months": 24,          # > 24 months = LTCG for listed
    },
    "bonds": {
        "stcg_rate": "slab",
        "ltcg_rate": 0.125,
        "ltcg_exemption": 0,
        "holding_period_months": 12,          # Listed bonds: > 12 months
    },
    "gold_sgb": {
        "stcg_rate": "slab",
        "ltcg_rate": 0.125,
        "ltcg_exemption": 0,
        "holding_period_months": 24,
        "maturity_exempt": True,              # No LTCG tax if held to maturity
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# CESS & SURCHARGE
# ─────────────────────────────────────────────────────────────────────────────

HEALTH_EDUCATION_CESS = 0.04  # 4% on total tax

SURCHARGE_NEW_REGIME = [
    (0,        5000000,   0.00),
    (5000000,  10000000,  0.10),
    (10000000, 20000000,  0.15),
    (20000000, 50000000,  0.25),
    (50000000, float('inf'), 0.25),   # Capped at 25% for new regime
]

# ─────────────────────────────────────────────────────────────────────────────
# DEDUCTION LIMITS
# ─────────────────────────────────────────────────────────────────────────────

DEDUCTIONS = {
    "80C": 150000,          # PPF, ELSS, Tax Saver FD, LIC, etc.
    "80TTA": 10000,         # Savings account interest (non-senior)
    "80TTB": 50000,         # All interest income (senior citizens only)
    "80D": 25000,           # Health insurance (self) — 50K for seniors
    "standard_deduction_new": 75000,   # Standard deduction (salaried, new regime)
    "standard_deduction_old": 50000,   # Standard deduction (salaried, old regime)
}

# Rebate under section 87A
REBATE_87A = {
    "2023-24": {"limit_new": 700000,  "rebate_new": 25000, "limit_old": 500000, "rebate_old": 12500},
    "2024-25": {"limit_new": 700000,  "rebate_new": 25000, "limit_old": 500000, "rebate_old": 12500},
    "2025-26": {"limit_new": 1200000, "rebate_new": 60000, "limit_old": 500000, "rebate_old": 12500},
    "2026-27": {"limit_new": 1200000, "rebate_new": 60000, "limit_old": 500000, "rebate_old": 12500},
}

# ─────────────────────────────────────────────────────────────────────────────
# FINANCIAL YEAR HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_fy_from_date(d: date) -> str:
    """Return FY string (e.g., '2025-26') for a given date."""
    if d.month >= 4:
        return f"{d.year}-{str(d.year + 1)[-2:]}"
    else:
        return f"{d.year - 1}-{str(d.year)[-2:]}"


def get_current_fy() -> str:
    """Return the current financial year string."""
    return get_fy_from_date(date.today())


def get_fy_start_end(fy: str) -> tuple:
    """Return (start_date, end_date) for a given FY string like '2025-26'."""
    start_year = int(fy.split("-")[0])
    end_year = start_year + 1
    return (date(start_year, 4, 1), date(end_year, 3, 31))


def get_all_fys(start_fy: str = "2023-24", end_fy: Optional[str] = None) -> list:
    """Return list of FY strings from start_fy to end_fy (inclusive)."""
    if end_fy is None:
        end_fy = get_current_fy()
    start_year = int(start_fy.split("-")[0])
    end_year = int(end_fy.split("-")[0])
    return [f"{y}-{str(y+1)[-2:]}" for y in range(start_year, end_year + 1)]


def parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse a date string (YYYY-MM-DD) to a date object."""
    if date_str is None:
        return None
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def get_months_between(start: date, end: date) -> int:
    """Return number of months between two dates (approximate)."""
    return (end.year - start.year) * 12 + (end.month - start.month)


def format_indian_currency(amount: float) -> str:
    """Format a number in Indian currency style: ₹12,34,567.89"""
    if amount < 0:
        return f"-{format_indian_currency(-amount)}"
    
    integer_part = int(amount)
    decimal_part = round(amount - integer_part, 2)
    
    s = str(integer_part)
    if len(s) <= 3:
        formatted = s
    else:
        last_three = s[-3:]
        remaining = s[:-3]
        # Group remaining digits in pairs from right
        groups = []
        while remaining:
            groups.append(remaining[-2:])
            remaining = remaining[:-2]
        groups.reverse()
        formatted = ",".join(groups) + "," + last_three
    
    if decimal_part > 0:
        return f"₹{formatted}.{str(decimal_part).split('.')[1]:0<2}"
    return f"₹{formatted}"


def get_tax_slabs(fy: str, regime: str = "new") -> list:
    """Get tax slabs for a given FY and regime."""
    if regime == "new":
        return NEW_REGIME_SLABS.get(fy, NEW_REGIME_SLABS["2026-27"])
    else:
        return OLD_REGIME_SLABS.get(fy, OLD_REGIME_SLABS["2026-27"])


def calculate_income_tax(taxable_income: float, fy: str, regime: str = "new") -> dict:
    """
    Calculate income tax for given taxable income, FY, and regime.
    Returns dict with slab-wise breakdown, total tax, cess, surcharge, and net tax.
    """
    slabs = get_tax_slabs(fy, regime)
    rebate_info = REBATE_87A.get(fy, REBATE_87A["2026-27"])
    
    slab_breakdown = []
    total_tax = 0.0
    
    for lower, upper, rate in slabs:
        if taxable_income <= lower:
            break
        taxable_in_slab = min(taxable_income, upper) - lower
        tax_in_slab = taxable_in_slab * rate
        slab_breakdown.append({
            "lower": lower,
            "upper": upper if upper != float('inf') else None,
            "rate": rate,
            "taxable_amount": taxable_in_slab,
            "tax": tax_in_slab,
        })
        total_tax += tax_in_slab
    
    # Apply rebate u/s 87A
    rebate = 0.0
    if regime == "new":
        if taxable_income <= rebate_info["limit_new"]:
            rebate = min(total_tax, rebate_info["rebate_new"])
    else:
        if taxable_income <= rebate_info["limit_old"]:
            rebate = min(total_tax, rebate_info["rebate_old"])
    
    tax_after_rebate = max(0, total_tax - rebate)
    
    # Surcharge (new regime)
    surcharge = 0.0
    if regime == "new":
        for lower, upper, rate in SURCHARGE_NEW_REGIME:
            if lower <= taxable_income < upper:
                surcharge = tax_after_rebate * rate
                break
    
    tax_plus_surcharge = tax_after_rebate + surcharge
    
    # Health & Education Cess
    cess = tax_plus_surcharge * HEALTH_EDUCATION_CESS
    
    net_tax = tax_plus_surcharge + cess
    
    return {
        "taxable_income": taxable_income,
        "slab_breakdown": slab_breakdown,
        "gross_tax": total_tax,
        "rebate_87a": rebate,
        "tax_after_rebate": tax_after_rebate,
        "surcharge": surcharge,
        "cess": cess,
        "net_tax_payable": round(net_tax, 2),
        "effective_rate": round(net_tax / taxable_income * 100, 2) if taxable_income > 0 else 0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# TDS HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_tds_threshold(investment_type: str, is_bank: bool, is_senior: bool = False) -> float:
    """Get TDS threshold for a given investment type."""
    if investment_type in ("FD", "RD"):
        if is_bank:
            return TDS_RATES["fd_rd_bank"]["threshold_senior" if is_senior else "threshold_non_senior"]
        else:
            return TDS_RATES["fd_rd_nbfc"]["threshold"]
    elif investment_type == "Bonds":
        return TDS_RATES["bond_interest"]["threshold"]
    elif investment_type in ("MF", "Stocks"):
        return TDS_RATES["mf_dividend"]["threshold"]
    return 0


def get_tds_rate(investment_type: str, is_bank: bool, has_pan: bool = True) -> float:
    """Get TDS rate for a given investment type."""
    rate_key = "rate" if has_pan else "rate_no_pan"
    
    if investment_type in ("FD", "RD"):
        if is_bank:
            return TDS_RATES["fd_rd_bank"][rate_key]
        else:
            return TDS_RATES["fd_rd_nbfc"][rate_key]
    elif investment_type == "Bonds":
        return TDS_RATES["bond_interest"][rate_key]
    elif investment_type in ("MF",):
        return TDS_RATES["mf_dividend"][rate_key]
    return 0
