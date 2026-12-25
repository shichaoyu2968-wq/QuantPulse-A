"""Technical indicators and quantitative risk analytics using Pandas & NumPy."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE = 0.02


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute MA5/20/60, MACD(12, 26, 9), daily return, and drawdown series.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a numeric 'close' column sorted in ascending date order.
    """
    if df is None or df.empty:
        raise ValueError("输入行情数据为空，无法计算技术指标。")
    if "close" not in df.columns:
        raise ValueError("行情数据缺少 'close' 列。")

    out = df.copy()
    close = pd.to_numeric(out["close"], errors="coerce")

    # Simple Moving Averages
    out["ma5"] = close.rolling(window=5, min_periods=5).mean()
    out["ma20"] = close.rolling(window=20, min_periods=20).mean()
    out["ma60"] = close.rolling(window=60, min_periods=60).mean()

    # MACD (12, 26, 9) following A-share convention: histogram = 2 * (DIF - DEA)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd_dif"] = ema12 - ema26
    out["macd_dea"] = out["macd_dif"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = 2.0 * (out["macd_dif"] - out["macd_dea"])

    # Daily return & running drawdown
    out["daily_return"] = close.pct_change()
    running_peak = close.cummax()
    out["drawdown"] = close / running_peak - 1.0

    return out


def calculate_risk_metrics(
    df: pd.DataFrame,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Compute core return and risk profile metrics from daily close prices.

    Returns a dictionary containing:
    - latest_close: latest closing price
    - latest_change: absolute price change vs previous trading day
    - latest_pct_chg: percentage change (%) vs previous trading day
    - period_return: cumulative return ratio over the window
    - annualized_return: annualized mean return ratio
    - annualized_volatility: annualized standard deviation of daily returns
    - max_drawdown: minimum peak-to-trough drawdown ratio (<= 0)
    - sharpe_ratio: annualized Sharpe ratio using `risk_free_rate`
    - var_95: 95% historical daily Value at Risk (5th percentile daily return)
    - trading_days_count: number of valid trading days
    """
    if df is None or df.empty or "close" not in df.columns:
        raise ValueError("行情数据不足，无法计算风险指标。")

    close = pd.to_numeric(df["close"], errors="coerce").dropna().reset_index(drop=True)
    if close.empty:
        raise ValueError("收盘价数据无效，无法计算风险指标。")

    latest_close = float(close.iloc[-1])
    if len(close) >= 2:
        prev_close = float(close.iloc[-2])
        latest_change = latest_close - prev_close
        computed_pct_chg = (latest_change / prev_close * 100.0) if prev_close != 0 else np.nan
    else:
        latest_change = 0.0
        computed_pct_chg = 0.0

    # Prefer exchange-reported pct_chg when present and finite; otherwise use computed
    if "pct_chg" in df.columns and pd.notna(df["pct_chg"].iloc[-1]):
        latest_pct_chg = float(df["pct_chg"].iloc[-1])
    else:
        latest_pct_chg = float(computed_pct_chg)

    returns = close.pct_change().dropna()
    period_return = float(close.iloc[-1] / close.iloc[0] - 1.0) if len(close) >= 2 and close.iloc[0] != 0 else 0.0

    drawdown_series = close / close.cummax() - 1.0
    max_drawdown = float(drawdown_series.min()) if not drawdown_series.empty else 0.0

    if len(returns) >= 2:
        daily_mean = float(returns.mean())
        daily_std = float(returns.std(ddof=1))
        annualized_return = daily_mean * trading_days
        annualized_volatility = daily_std * float(np.sqrt(trading_days))

        if daily_std > 0 and np.isfinite(daily_std):
            daily_rf = risk_free_rate / trading_days
            sharpe_ratio = float(((daily_mean - daily_rf) / daily_std) * np.sqrt(trading_days))
        else:
            sharpe_ratio = float("nan")

        var_95 = float(returns.quantile(0.05))
    else:
        annualized_return = float("nan")
        annualized_volatility = float("nan")
        sharpe_ratio = float("nan")
        var_95 = float("nan")

    return {
        "latest_close": latest_close,
        "latest_change": latest_change,
        "latest_pct_chg": latest_pct_chg,
        "period_return": period_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
        "var_95": var_95,
        "trading_days_count": float(len(close)),
    }
