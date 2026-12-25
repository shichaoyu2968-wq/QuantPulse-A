"""Extensible anomaly detection rules and event-study backtesting engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
import pandas as pd

DEFAULT_HORIZONS: tuple[int, ...] = (5, 10, 20)


class BaseAnomalyRule(ABC):
    """Abstract base class for pluggable A-share anomaly detection rules."""

    rule_id: str = "base_rule"
    name: str = "基础异动规则"

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable summary of the active rule and its parameters."""

    @abstractmethod
    def detect(self, df: pd.DataFrame) -> pd.Series:
        """Return a boolean Series aligned to df.index marking signal trigger days.

        Implementations must avoid look-ahead bias (baselines computed strictly from
        past trading days prior to the trigger day).
        """

    def explain(self, df: pd.DataFrame, pos: int) -> str:
        """Return a concise diagnostic explanation for a trigger at integer index `pos`."""
        return self.description


class VolumeBreakoutRule(BaseAnomalyRule):
    """放量突破 N 日新高（默认 N=20，量比 >= 1.5x）."""

    rule_id = "volume_breakout"

    def __init__(
        self,
        lookback_window: int = 20,
        volume_ratio_threshold: float = 1.5,
    ) -> None:
        if lookback_window < 2:
            raise ValueError("回看窗口至少为 2 个交易日。")
        if volume_ratio_threshold <= 0:
            raise ValueError("放量倍数阈值必须大于 0。")
        self.lookback_window = int(lookback_window)
        self.volume_ratio_threshold = float(volume_ratio_threshold)
        self.name = f"放量突破{self.lookback_window}日新高"

    @property
    def description(self) -> str:
        return (
            f"收盘价突破前 {self.lookback_window} 日最高价，"
            f"且成交量 ≥ 前 {self.lookback_window} 日均量的 {self.volume_ratio_threshold:.1f} 倍"
        )

    def _compute_baselines(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        prev_high = (
            pd.to_numeric(df["high"], errors="coerce")
            .shift(1)
            .rolling(window=self.lookback_window, min_periods=self.lookback_window)
            .max()
        )
        prev_vol_ma = (
            pd.to_numeric(df["volume"], errors="coerce")
            .shift(1)
            .rolling(window=self.lookback_window, min_periods=self.lookback_window)
            .mean()
        )
        return prev_high, prev_vol_ma

    def detect(self, df: pd.DataFrame) -> pd.Series:
        if df is None or df.empty:
            return pd.Series(dtype=bool)
        close = pd.to_numeric(df["close"], errors="coerce")
        volume = pd.to_numeric(df["volume"], errors="coerce")
        prev_high, prev_vol_ma = self._compute_baselines(df)

        signal = (
            (close > prev_high)
            & (prev_vol_ma > 0)
            & (volume >= prev_vol_ma * self.volume_ratio_threshold)
        )
        return signal.fillna(False).astype(bool)

    def explain(self, df: pd.DataFrame, pos: int) -> str:
        prev_high, prev_vol_ma = self._compute_baselines(df)
        close_val = float(df["close"].iloc[pos])
        high_val = float(prev_high.iloc[pos])
        vol_val = float(df["volume"].iloc[pos])
        vol_base = float(prev_vol_ma.iloc[pos])
        vol_ratio = vol_val / vol_base if vol_base > 0 else float("nan")
        return (
            f"收盘 {close_val:.2f} > 前{self.lookback_window}日高点 {high_val:.2f}，"
            f"量比 {vol_ratio:.2f}x"
        )


class MacdGoldenCrossRule(BaseAnomalyRule):
    """MACD 金叉（DIF 由下向上穿越 DEA）."""

    rule_id = "macd_golden_cross"

    def __init__(
        self,
        fast_span: int = 12,
        slow_span: int = 26,
        signal_span: int = 9,
    ) -> None:
        if fast_span < 2 or slow_span <= fast_span or signal_span < 2:
            raise ValueError("MACD 参数需满足 2 <= fast_span < slow_span 且 signal_span >= 2。")
        self.fast_span = int(fast_span)
        self.slow_span = int(slow_span)
        self.signal_span = int(signal_span)
        self.name = "MACD 金叉"

    @property
    def description(self) -> str:
        return (
            f"MACD({self.fast_span}, {self.slow_span}, {self.signal_span}) "
            f"DIF 由下向上穿越 DEA（柱体由负转正）"
        )

    def _compute_macd(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        close = pd.to_numeric(df["close"], errors="coerce")
        ema_fast = close.ewm(span=self.fast_span, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow_span, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=self.signal_span, adjust=False).mean()
        hist = 2.0 * (dif - dea)
        return dif, dea, hist

    def detect(self, df: pd.DataFrame) -> pd.Series:
        if df is None or df.empty:
            return pd.Series(dtype=bool)
        dif, dea, _ = self._compute_macd(df)
        cross = (dif.shift(1) <= dea.shift(1)) & (dif > dea)
        # Skip initial EMA warm-up period to avoid startup noise
        valid_mask = pd.Series(np.arange(len(df)) >= self.slow_span, index=df.index)
        return (cross & valid_mask).fillna(False).astype(bool)

    def explain(self, df: pd.DataFrame, pos: int) -> str:
        dif, dea, hist = self._compute_macd(df)
        return (
            f"DIF({float(dif.iloc[pos]):.3f}) 上穿 DEA({float(dea.iloc[pos]):.3f})，"
            f"MACD柱 {float(hist.iloc[pos]):+.3f}"
        )


class VolatilityBreakoutRule(BaseAnomalyRule):
    """单日波动率突破 K 倍标准差（默认滚动 20 日窗口，2.0σ）."""

    rule_id = "volatility_spike"

    def __init__(
        self,
        vol_window: int = 20,
        std_multiplier: float = 2.0,
    ) -> None:
        if vol_window < 5:
            raise ValueError("波动率统计窗口至少为 5 个交易日。")
        if std_multiplier <= 0:
            raise ValueError("标准差倍数必须大于 0。")
        self.vol_window = int(vol_window)
        self.std_multiplier = float(std_multiplier)
        self.name = f"单日波动率突破{self.std_multiplier:.1f}倍标准差"

    @property
    def description(self) -> str:
        return (
            f"单日收益率绝对值突破前 {self.vol_window} 日收益率标准差的 "
            f"{self.std_multiplier:.1f} 倍"
        )

    def _compute_stats(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        daily_ret = pd.to_numeric(df["close"], errors="coerce").pct_change()
        rolling_std = (
            daily_ret.shift(1)
            .rolling(window=self.vol_window, min_periods=self.vol_window)
            .std(ddof=1)
        )
        return daily_ret, rolling_std

    def detect(self, df: pd.DataFrame) -> pd.Series:
        if df is None or df.empty:
            return pd.Series(dtype=bool)
        daily_ret, rolling_std = self._compute_stats(df)
        signal = (rolling_std > 0) & (daily_ret.abs() > self.std_multiplier * rolling_std)
        return signal.fillna(False).astype(bool)

    def explain(self, df: pd.DataFrame, pos: int) -> str:
        daily_ret, rolling_std = self._compute_stats(df)
        r_val = float(daily_ret.iloc[pos])
        s_val = float(rolling_std.iloc[pos])
        sigma = abs(r_val) / s_val if s_val > 0 else float("nan")
        return f"单日涨跌 {r_val * 100:+.2f}%，达前{self.vol_window}日波动率 {sigma:.2f}σ"


def evaluate_stock_events(
    df: pd.DataFrame,
    rules: Sequence[BaseAnomalyRule],
    symbol: str,
    stock_name: str = "",
    horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Scan one stock's daily history across rules and compute forward returns."""
    event_columns = [
        "symbol",
        "name",
        "trigger_date",
        "days_ago",
        "rule_id",
        "rule_name",
        "trigger_close",
        "trigger_pct_chg",
        "latest_close",
        "since_trigger_ret",
        "detail",
        *[f"ret_{h}d" for h in horizons],
    ]
    if df is None or df.empty or not rules:
        return pd.DataFrame(columns=event_columns)

    work = df.reset_index(drop=True)
    n_rows = len(work)
    closes = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=float)
    latest_close = float(closes[-1])
    pct_col = pd.to_numeric(work["pct_chg"], errors="coerce") if "pct_chg" in work.columns else work["close"].pct_change() * 100.0
    dates = pd.to_datetime(work["date"])
    display_name = stock_name or symbol

    records: list[dict[str, Any]] = []
    for rule in rules:
        mask = rule.detect(work)
        trigger_positions = np.flatnonzero(mask.to_numpy(dtype=bool))
        for pos in trigger_positions:
            pos_int = int(pos)
            entry_close = float(closes[pos_int])
            if not np.isfinite(entry_close) or entry_close <= 0:
                continue

            pct_val = float(pct_col.iloc[pos_int]) if pd.notna(pct_col.iloc[pos_int]) else float("nan")
            rec: dict[str, Any] = {
                "symbol": symbol,
                "name": display_name,
                "trigger_date": dates.iloc[pos_int],
                "days_ago": (n_rows - 1) - pos_int,
                "rule_id": rule.rule_id,
                "rule_name": rule.name,
                "trigger_close": entry_close,
                "trigger_pct_chg": pct_val,
                "latest_close": latest_close,
                "since_trigger_ret": (latest_close / entry_close - 1.0),
                "detail": rule.explain(work, pos_int),
            }
            for h in horizons:
                if pos_int + h < n_rows and np.isfinite(closes[pos_int + h]):
                    rec[f"ret_{h}d"] = float(closes[pos_int + h] / entry_close - 1.0)
                else:
                    rec[f"ret_{h}d"] = float("nan")
            records.append(rec)

    if not records:
        return pd.DataFrame(columns=event_columns)

    return pd.DataFrame(records, columns=event_columns)


def summarize_event_study(
    events_df: pd.DataFrame,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> dict[int, dict[str, float]]:
    """Compute sample count, average return, median return, and win rate per horizon."""
    summary: dict[int, dict[str, float]] = {}
    for h in horizons:
        col = f"ret_{h}d"
        if events_df is None or events_df.empty or col not in events_df.columns:
            summary[h] = {
                "count": 0,
                "mean_return": float("nan"),
                "median_return": float("nan"),
                "win_rate": float("nan"),
                "std_return": float("nan"),
            }
            continue

        valid = pd.to_numeric(events_df[col], errors="coerce").dropna()
        count = int(len(valid))
        if count == 0:
            summary[h] = {
                "count": 0,
                "mean_return": float("nan"),
                "median_return": float("nan"),
                "win_rate": float("nan"),
                "std_return": float("nan"),
            }
        else:
            summary[h] = {
                "count": count,
                "mean_return": float(valid.mean()),
                "median_return": float(valid.median()),
                "win_rate": float((valid > 0).mean()),
                "std_return": float(valid.std(ddof=1)) if count > 1 else 0.0,
            }
    return summary


def summarize_event_study_by_rule(
    events_df: pd.DataFrame,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Break down event-study sample count, mean return, and win rate by anomaly rule."""
    if events_df is None or events_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for rule_name, grp in events_df.groupby("rule_name", sort=False):
        stats = summarize_event_study(grp, horizons=horizons)
        row: dict[str, Any] = {
            "异动规则": rule_name,
            "历史触发次数": int(len(grp)),
        }
        for h in horizons:
            s = stats[h]
            row[f"{h}日均值(%)"] = s["mean_return"] * 100.0 if np.isfinite(s["mean_return"]) else float("nan")
            row[f"{h}日胜率(%)"] = s["win_rate"] * 100.0 if np.isfinite(s["win_rate"]) else float("nan")
        rows.append(row)

    return pd.DataFrame(rows)


def run_event_study(
    stock_frames: dict[str, pd.DataFrame],
    rules: Sequence[BaseAnomalyRule],
    stock_names: dict[str, str] | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    recent_window: int = 5,
) -> dict[str, Any]:
    """Run anomaly detection and forward-return event study across a stock pool.

    Returns a dictionary containing:
    - events_df: all historical trigger events with 5d/10d/20d forward returns
    - recent_signals_df: subset triggered within the last `recent_window` trading days
    - summary: aggregate event-study metrics per horizon (5/10/20 days)
    - rule_summary_df: per-rule event-study summary table
    """
    names_map = stock_names or {}
    parts: list[pd.DataFrame] = []

    for symbol, df in stock_frames.items():
        if df is None or df.empty:
            continue
        stock_events = evaluate_stock_events(
            df=df,
            rules=rules,
            symbol=symbol,
            stock_name=names_map.get(symbol, symbol),
            horizons=horizons,
        )
        if not stock_events.empty:
            parts.append(stock_events)

    if parts:
        events_df = (
            pd.concat(parts, ignore_index=True)
            .sort_values(["trigger_date", "symbol", "rule_name"], ascending=[False, True, True])
            .reset_index(drop=True)
        )
    else:
        events_df = evaluate_stock_events(pd.DataFrame(), rules, symbol="", horizons=horizons)

    recent_cutoff = max(0, int(recent_window) - 1)
    if not events_df.empty:
        recent_signals_df = (
            events_df.loc[events_df["days_ago"] <= recent_cutoff]
            .sort_values(["days_ago", "trigger_pct_chg"], ascending=[True, False])
            .reset_index(drop=True)
        )
    else:
        recent_signals_df = events_df.copy()

    return {
        "events_df": events_df,
        "recent_signals_df": recent_signals_df,
        "summary": summarize_event_study(events_df, horizons=horizons),
        "rule_summary_df": summarize_event_study_by_rule(events_df, horizons=horizons),
    }
