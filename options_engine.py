"""Black-Scholes-Merton option pricing, Greeks, IV solver, and PCR sentiment engine."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

OptionType = Literal["call", "put"]

DEFAULT_RISK_FREE_RATE = 0.02
DAYS_PER_YEAR = 365.0


class BasePricingModel(ABC):
    """Abstract base class for extensible option pricing models (BSM, Binomial, MC, etc.)."""

    model_name: str = "BasePricingModel"

    @abstractmethod
    def price(
        self,
        spot: float,
        strike: float,
        time_to_maturity: float,
        rate: float,
        volatility: float,
        option_type: OptionType = "call",
        dividend_yield: float = 0.0,
    ) -> float:
        """Compute theoretical option price."""

    @abstractmethod
    def greeks(
        self,
        spot: float,
        strike: float,
        time_to_maturity: float,
        rate: float,
        volatility: float,
        option_type: OptionType = "call",
        dividend_yield: float = 0.0,
    ) -> dict[str, float]:
        """Compute option sensitivities (Delta, Gamma, Vega, Theta, Rho)."""

    @abstractmethod
    def implied_volatility(
        self,
        market_price: float,
        spot: float,
        strike: float,
        time_to_maturity: float,
        rate: float,
        option_type: OptionType = "call",
        dividend_yield: float = 0.0,
    ) -> float:
        """Invert theoretical pricing formula to solve implied volatility."""


class BlackScholesModel(BasePricingModel):
    """Standard Black-Scholes-Merton European option pricing and Greeks engine."""

    model_name = "Black-Scholes-Merton"

    @staticmethod
    def _validate_option_type(option_type: str) -> OptionType:
        normalized = (option_type or "").strip().lower()
        if normalized not in ("call", "put"):
            raise ValueError("option_type 必须为 'call' 或 'put'。")
        return normalized  # type: ignore[return-value]

    @staticmethod
    def _d1_d2(
        spot: float,
        strike: float,
        time_to_maturity: float,
        rate: float,
        volatility: float,
        dividend_yield: float = 0.0,
    ) -> tuple[float, float]:
        sqrt_t = math.sqrt(time_to_maturity)
        sigma_sqrt_t = volatility * sqrt_t
        d1 = (
            math.log(spot / strike)
            + (rate - dividend_yield + 0.5 * volatility * volatility) * time_to_maturity
        ) / sigma_sqrt_t
        d2 = d1 - sigma_sqrt_t
        return d1, d2

    def price(
        self,
        spot: float,
        strike: float,
        time_to_maturity: float,
        rate: float,
        volatility: float,
        option_type: OptionType = "call",
        dividend_yield: float = 0.0,
    ) -> float:
        opt_type = self._validate_option_type(option_type)
        if spot <= 0 or strike <= 0:
            raise ValueError("标的现价 S 与行权价 K 必须大于 0。")

        if time_to_maturity <= 0:
            return max(spot - strike, 0.0) if opt_type == "call" else max(strike - spot, 0.0)

        disc_q = math.exp(-dividend_yield * time_to_maturity)
        disc_r = math.exp(-rate * time_to_maturity)

        if volatility <= 1e-12:
            if opt_type == "call":
                return max(spot * disc_q - strike * disc_r, 0.0)
            return max(strike * disc_r - spot * disc_q, 0.0)

        d1, d2 = self._d1_d2(spot, strike, time_to_maturity, rate, volatility, dividend_yield)
        if opt_type == "call":
            return float(spot * disc_q * norm.cdf(d1) - strike * disc_r * norm.cdf(d2))
        return float(strike * disc_r * norm.cdf(-d2) - spot * disc_q * norm.cdf(-d1))

    def greeks(
        self,
        spot: float,
        strike: float,
        time_to_maturity: float,
        rate: float,
        volatility: float,
        option_type: OptionType = "call",
        dividend_yield: float = 0.0,
    ) -> dict[str, float]:
        """Return Delta, Gamma, Vega (per +1% vol), Theta (per calendar day), and Rho (per +1% rate)."""
        opt_type = self._validate_option_type(option_type)
        if spot <= 0 or strike <= 0:
            raise ValueError("标的现价 S 与行权价 K 必须大于 0。")

        if time_to_maturity <= 1e-9 or volatility <= 1e-9:
            if opt_type == "call":
                delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
            else:
                delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
            return {
                "delta": delta,
                "gamma": 0.0,
                "vega": 0.0,
                "theta": 0.0,
                "rho": 0.0,
            }

        sqrt_t = math.sqrt(time_to_maturity)
        disc_q = math.exp(-dividend_yield * time_to_maturity)
        disc_r = math.exp(-rate * time_to_maturity)
        d1, d2 = self._d1_d2(spot, strike, time_to_maturity, rate, volatility, dividend_yield)
        pdf_d1 = float(norm.pdf(d1))

        gamma = (disc_q * pdf_d1) / (spot * volatility * sqrt_t)
        # Vega per +1% (+0.01) change in implied volatility
        vega = (spot * disc_q * pdf_d1 * sqrt_t) / 100.0

        if opt_type == "call":
            delta = disc_q * float(norm.cdf(d1))
            theta_annual = (
                -(spot * disc_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
                - rate * strike * disc_r * float(norm.cdf(d2))
                + dividend_yield * spot * disc_q * float(norm.cdf(d1))
            )
            rho = (strike * time_to_maturity * disc_r * float(norm.cdf(d2))) / 100.0
        else:
            delta = disc_q * (float(norm.cdf(d1)) - 1.0)
            theta_annual = (
                -(spot * disc_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
                + rate * strike * disc_r * float(norm.cdf(-d2))
                - dividend_yield * spot * disc_q * float(norm.cdf(-d1))
            )
            rho = -(strike * time_to_maturity * disc_r * float(norm.cdf(-d2))) / 100.0

        # Theta expressed per calendar day
        theta_daily = theta_annual / DAYS_PER_YEAR

        return {
            "delta": float(delta),
            "gamma": float(gamma),
            "vega": float(vega),
            "theta": float(theta_daily),
            "rho": float(rho),
        }

    def implied_volatility(
        self,
        market_price: float,
        spot: float,
        strike: float,
        time_to_maturity: float,
        rate: float,
        option_type: OptionType = "call",
        dividend_yield: float = 0.0,
        vol_lower: float = 1e-4,
        vol_upper: float = 5.0,
    ) -> float:
        """Invert BSM price with scipy.optimize.brentq to obtain annualized IV."""
        opt_type = self._validate_option_type(option_type)
        if (
            not math.isfinite(market_price)
            or market_price <= 0
            or spot <= 0
            or strike <= 0
            or time_to_maturity <= 0
        ):
            return float("nan")

        disc_q = math.exp(-dividend_yield * time_to_maturity)
        disc_r = math.exp(-rate * time_to_maturity)

        if opt_type == "call":
            intrinsic_lb = max(spot * disc_q - strike * disc_r, 0.0)
            upper_bound = spot * disc_q
        else:
            intrinsic_lb = max(strike * disc_r - spot * disc_q, 0.0)
            upper_bound = strike * disc_r

        # Market price must lie strictly inside theoretical no-arbitrage bounds
        if market_price <= intrinsic_lb + 1e-7 or market_price >= upper_bound - 1e-7:
            return float("nan")

        def objective(sigma: float) -> float:
            return self.price(spot, strike, time_to_maturity, rate, sigma, opt_type, dividend_yield) - market_price

        try:
            f_low = objective(vol_lower)
            f_high = objective(vol_upper)
            if not (math.isfinite(f_low) and math.isfinite(f_high)) or f_low * f_high > 0:
                return float("nan")
            return float(brentq(objective, vol_lower, vol_upper, xtol=1e-6, maxiter=100))
        except Exception:
            return float("nan")


def classify_pcr_sentiment(composite_pcr: float) -> dict[str, str]:
    """Map composite Put-Call Ratio into a clear Chinese market sentiment rating."""
    if not math.isfinite(composite_pcr):
        return {
            "rating": "数据不足",
            "tone": "neutral",
            "summary": "当前有效成交量或持仓量不足，无法生成 PCR 情绪评级。",
        }
    if composite_pcr < 0.70:
        return {
            "rating": "偏多乐观",
            "tone": "bullish",
            "summary": "认购期权交投显著占优，市场看涨情绪浓厚，需留意短线过热回撤风险。",
        }
    if composite_pcr < 0.90:
        return {
            "rating": "温和偏多",
            "tone": "mild_bullish",
            "summary": "认购需求略高于认沽，市场风险偏好处于偏积极区间。",
        }
    if composite_pcr <= 1.10:
        return {
            "rating": "中性均衡",
            "tone": "neutral",
            "summary": "多空认购/认沽配置基本均衡，市场处于震荡观望状态。",
        }
    if composite_pcr <= 1.30:
        return {
            "rating": "温和偏空（防御升温）",
            "tone": "mild_bearish",
            "summary": "认沽对冲需求抬升，机构防御与下行保护意愿增强。",
        }
    return {
        "rating": "谨慎避险 / 恐慌偏高",
        "tone": "bearish",
        "summary": "认沽占比显著偏高，避险情绪浓厚；若极端高位持续，可关注逆向情绪拐点。",
    }


def analyze_option_chain(
    chain_df: pd.DataFrame,
    spot_price: float,
    days_to_expiry: int,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    model: BasePricingModel | None = None,
) -> dict[str, Any]:
    """Compute PCR sentiment metrics and per-strike BSM implied volatilities."""
    pricing_model = model or BlackScholesModel()
    if chain_df is None or chain_df.empty:
        raise ValueError("期权链数据为空，无法计算 PCR 与隐含波动率。")

    df = chain_df.copy()
    t_years = max(float(days_to_expiry), 1.0) / DAYS_PER_YEAR

    iv_list: list[float] = []
    delta_list: list[float] = []
    gamma_list: list[float] = []
    vega_list: list[float] = []
    theta_list: list[float] = []
    rho_list: list[float] = []

    for row in df.itertuples(index=False):
        strike = float(row.strike)
        opt_type: OptionType = "call" if str(row.option_type).lower() == "call" else "put"
        # Prefer mid-quote for cleaner smile inversion, fall back to last traded price
        mid_p = float(row.mid_price) if pd.notna(row.mid_price) else float("nan")
        last_p = float(row.last_price) if pd.notna(row.last_price) else float("nan")
        ref_price = mid_p if (math.isfinite(mid_p) and mid_p > 0) else last_p

        iv = pricing_model.implied_volatility(
            market_price=ref_price,
            spot=spot_price,
            strike=strike,
            time_to_maturity=t_years,
            rate=risk_free_rate,
            option_type=opt_type,
        )
        # Filter extreme numerical wing outliers outside [1%, 250%]
        if not (math.isfinite(iv) and 0.01 <= iv <= 2.50):
            iv = float("nan")
        iv_list.append(iv)

        if math.isfinite(iv):
            g = pricing_model.greeks(spot_price, strike, t_years, risk_free_rate, iv, opt_type)
            delta_list.append(g["delta"])
            gamma_list.append(g["gamma"])
            vega_list.append(g["vega"])
            theta_list.append(g["theta"])
            rho_list.append(g["rho"])
        else:
            delta_list.append(float("nan"))
            gamma_list.append(float("nan"))
            vega_list.append(float("nan"))
            theta_list.append(float("nan"))
            rho_list.append(float("nan"))

    df["iv"] = iv_list
    df["iv_pct"] = pd.to_numeric(df["iv"], errors="coerce") * 100.0
    df["delta"] = delta_list
    df["gamma"] = gamma_list
    df["vega"] = vega_list
    df["theta"] = theta_list
    df["rho"] = rho_list
    df["moneyness"] = df["strike"] / float(spot_price)

    calls = df.loc[df["option_type"] == "call"]
    puts = df.loc[df["option_type"] == "put"]

    call_vol = float(pd.to_numeric(calls["volume"], errors="coerce").fillna(0.0).sum())
    put_vol = float(pd.to_numeric(puts["volume"], errors="coerce").fillna(0.0).sum())
    call_oi = float(pd.to_numeric(calls["open_interest"], errors="coerce").fillna(0.0).sum())
    put_oi = float(pd.to_numeric(puts["open_interest"], errors="coerce").fillna(0.0).sum())

    volume_pcr = (put_vol / call_vol) if call_vol > 0 else float("nan")
    oi_pcr = (put_oi / call_oi) if call_oi > 0 else float("nan")

    valid_pcrs = [v for v in (volume_pcr, oi_pcr) if math.isfinite(v)]
    composite_pcr = float(np.mean(valid_pcrs)) if valid_pcrs else float("nan")
    sentiment = classify_pcr_sentiment(composite_pcr)

    # Prefer standard (non-adjusted) contracts for ATM IV & skew calculation when available
    std_df = df.loc[~df["is_adjusted"]] if "is_adjusted" in df.columns and (~df["is_adjusted"]).any() else df
    valid_iv_df = std_df.dropna(subset=["iv"]).copy()

    if not valid_iv_df.empty:
        valid_iv_df["dist_to_spot"] = (valid_iv_df["strike"] - spot_price).abs()
        min_dist = float(valid_iv_df["dist_to_spot"].min())
        atm_rows = valid_iv_df.loc[valid_iv_df["dist_to_spot"] <= min_dist + 1e-6]
        atm_iv = float(atm_rows["iv"].mean())
        atm_strike = float(atm_rows["strike"].iloc[0])

        otm_puts = valid_iv_df.loc[(valid_iv_df["option_type"] == "put") & (valid_iv_df["strike"] < spot_price * 0.99)]
        otm_calls = valid_iv_df.loc[(valid_iv_df["option_type"] == "call") & (valid_iv_df["strike"] > spot_price * 1.01)]
        if not otm_puts.empty and not otm_calls.empty:
            iv_skew = float(otm_puts["iv"].mean() - otm_calls["iv"].mean())
        else:
            iv_skew = float("nan")
    else:
        atm_iv = float("nan")
        atm_strike = round(float(spot_price), 2)
        iv_skew = float("nan")

    return {
        "chain_df": df,
        "call_volume": call_vol,
        "put_volume": put_vol,
        "call_oi": call_oi,
        "put_oi": put_oi,
        "volume_pcr": volume_pcr,
        "oi_pcr": oi_pcr,
        "composite_pcr": composite_pcr,
        "sentiment": sentiment,
        "atm_iv": atm_iv,
        "atm_strike": atm_strike,
        "iv_skew": iv_skew,
        "valid_iv_count": int(df["iv"].notna().sum()),
    }
