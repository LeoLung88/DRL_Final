"""Multi-timeframe data utilities for W1+D1+H4+H1 SMC+DQN system (V2)."""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
from ta.trend import MACD
from smartmoneyconcepts import smc

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# ── FEATURE_COLUMNS (V2) ──
FEATURE_COLUMNS = [
    # W1 最高時區市場結構背景
    "w1_return_1",
    "w1_return_5",
    "w1_ma_gap_20",
    "w1_ma_gap_60",
    "w1_rsi",
    "w1_atr_pct",
    "w1_macd_diff",
    "w1_range_position",
    "w1_premium_zone",
    "w1_discount_zone",
    "w1_structure_direction",
    "w1_smc_bias",

    # D1 高時區 SMC 分析
    "d1_return_1",
    "d1_return_5",
    "d1_volume_change",
    "d1_ma_gap_20",
    "d1_ma_gap_60",
    "d1_rsi",
    "d1_atr_pct",
    "d1_macd_diff",
    "d1_range_position",
    "d1_premium_zone",
    "d1_discount_zone",
    "d1_structure_direction",
    "d1_smc_bias",

    # H4 主結構
    "h4_return_1",
    "h4_return_5",
    "h4_ma_gap_20",
    "h4_rsi",
    "h4_atr_pct",
    "h4_macd_diff",
    "h4_bos_bullish",
    "h4_bos_bearish",
    "h4_choch_bullish",
    "h4_choch_bearish",
    "h4_liquidity_sweep_high",
    "h4_liquidity_sweep_low",
    "h4_liquidity_sweep_bullish",
    "h4_liquidity_sweep_bearish",
    "h4_bullish_fvg",
    "h4_bearish_fvg",
    "h4_bullish_ob_distance",
    "h4_bearish_ob_distance",
    "h4_range_position",
    "h4_structure_direction",
    "h4_smc_bias",

    # H1 主交易決策時區
    "h1_return_1",
    "h1_return_5",
    "h1_volume_change",
    "h1_ma_gap_10",
    "h1_ma_gap_20",
    "h1_rsi",
    "h1_atr_pct",
    "h1_macd_diff",
    "h1_bos_bullish",
    "h1_bos_bearish",
    "h1_choch_bullish",
    "h1_choch_bearish",
    "h1_liquidity_sweep_high",
    "h1_liquidity_sweep_low",
    "h1_liquidity_sweep_bullish",
    "h1_liquidity_sweep_bearish",
    "h1_bullish_fvg",
    "h1_bearish_fvg",
    "h1_bullish_ob_distance",
    "h1_bearish_ob_distance",
    "h1_range_position",
    "h1_structure_direction",
    "h1_smc_bias",

    # 多時區共振
    "mtf_bullish_score",
    "mtf_bearish_score",
    "mtf_confluence_score",
    "mtf_conflict",
    "mtf_all_bullish",
    "mtf_all_bearish",
    "higher_tf_bullish",
    "higher_tf_bearish",

    # Multi-Timeframe Risk Reward Ratio features
    "w1_rr_risk_pct",
    "w1_rr_reward_pct",
    "w1_rr_ratio",
    "w1_rr_valid",
    "w1_rr_quality_score",
    "w1_pd_valid",

    "d1_rr_risk_pct",
    "d1_rr_reward_pct",
    "d1_rr_ratio",
    "d1_rr_valid",
    "d1_rr_quality_score",
    "d1_pd_valid",

    "h4_rr_risk_pct",
    "h4_rr_reward_pct",
    "h4_rr_ratio",
    "h4_rr_valid",
    "h4_rr_quality_score",
    "h4_pd_valid",

    "h1_rr_risk_pct",
    "h1_rr_reward_pct",
    "h1_rr_ratio",
    "h1_rr_valid",
    "h1_rr_quality_score",
    "h1_pd_valid",
]

for _prefix in ("w1", "d1", "h4", "h1"):
    FEATURE_COLUMNS.extend([
        f"{_prefix}_swing_high_event",
        f"{_prefix}_swing_low_event",
        f"{_prefix}_swing_high_version",
        f"{_prefix}_swing_low_version",
        f"{_prefix}_swing_high_replaced",
        f"{_prefix}_swing_low_replaced",
        f"{_prefix}_active_swing_high",
        f"{_prefix}_active_swing_low",
        f"{_prefix}_lib_swing_highlow",
        f"{_prefix}_lib_swing_level",
        f"{_prefix}_lib_fvg",
        f"{_prefix}_lib_fvg_top",
        f"{_prefix}_lib_fvg_bottom",
        f"{_prefix}_lib_bos",
        f"{_prefix}_lib_choch",
        f"{_prefix}_lib_bos_level",
        f"{_prefix}_lib_ob",
        f"{_prefix}_lib_ob_top",
        f"{_prefix}_lib_ob_bottom",
        f"{_prefix}_lib_ob_strength",
        f"{_prefix}_lib_liquidity",
        f"{_prefix}_lib_liquidity_level",
        f"{_prefix}_lib_liquidity_end",
        f"{_prefix}_lib_liquidity_swept",
    ])


# ── Datetime helpers ──

def ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df.empty:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    df = df.sort_index()
    df.index.name = None
    return df


def reset_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_datetime_index(df)
    out = df.copy()
    out["datetime"] = out.index
    out = out.reset_index(drop=True)
    out = out.sort_values("datetime")
    return out


# ── OHLCV helpers ──

def normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        level0 = list(df.columns.get_level_values(0))
        if "Open" in level0 or "Close" in level0:
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)
    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Adj Close": "adj_close", "Volume": "volume",
    })
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}. Available: {list(df.columns)}")
    df = df[required].copy().dropna()
    df = ensure_datetime_index(df)
    return df


def download_ohlcv_basic(ticker, start=None, end=None, interval="1d", period=None, progress_callback=None):
    from config import Config
    import sqlite3
    db_path = Config().outputs_dir / "stock_cache.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    
    conn.execute('''
        CREATE TABLE IF NOT EXISTS stock_data (
            ticker TEXT,
            interval TEXT,
            datetime TIMESTAMP,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL,
            UNIQUE(ticker, interval, datetime)
        )
    ''')
    conn.commit()

    query = f"SELECT * FROM stock_data WHERE ticker='{ticker}' AND interval='{interval}'"
    try:
        cached_df = pd.read_sql(query, conn, index_col='datetime', parse_dates=['datetime'])
        if not cached_df.empty:
            cached_df = cached_df.drop(columns=['ticker', 'interval'], errors='ignore')
            cached_df.index = pd.to_datetime(cached_df.index)
    except Exception:
        cached_df = pd.DataFrame()

    dl_start = start
    need_download = True

    if not cached_df.empty and start is not None:
        max_cached_date = cached_df.index.max()
        if pd.to_datetime(start) < max_cached_date:
            dl_start = (max_cached_date + pd.Timedelta(seconds=1)).strftime('%Y-%m-%d %H:%M:%S')
        
    if dl_start and end and not cached_df.empty:
        if pd.to_datetime(dl_start) >= pd.to_datetime(end):
            need_download = False

    # Force bypass yfinance for Taiwan stocks to avoid long timeout hangs from the yfinance timezone parsing bug
    if ticker.endswith(".TW") and not cached_df.empty:
        msg = f"Taiwan Stock detected. Bypassing yfinance and loading {ticker} ({interval}) directly from local database!"
        print(msg)
        if progress_callback:
            try:
                progress_callback(msg)
            except Exception:
                pass
        need_download = False

    kwargs = {"tickers": ticker, "interval": interval, "auto_adjust": True, "progress": False, "threads": True}
    if period is not None:
        kwargs["period"] = period
        need_download = True
    else:
        kwargs["start"] = dl_start
        kwargs["end"] = end

    new_df = pd.DataFrame()
    if need_download:
        msg = f"Downloading missing data for {ticker} ({interval}) from yfinance..."
        print(msg)
        if progress_callback:
            try:
                progress_callback(msg)
            except Exception:
                pass
        try:
            raw_new = yf.download(**kwargs)
            new_df = normalize_ohlcv_columns(raw_new)
            
            if not new_df.empty:
                msg = f"Successfully downloaded {len(new_df)} rows for {ticker} ({interval}) from yfinance!"
                print(msg)
                if progress_callback:
                    try:
                        progress_callback(msg)
                    except Exception:
                        pass
                save_df = new_df.copy()
                save_df['ticker'] = ticker
                save_df['interval'] = interval
                save_df['datetime'] = save_df.index
                save_df.to_sql("temp_stock_data", conn, if_exists="replace", index=False)
                conn.execute('''
                    INSERT OR REPLACE INTO stock_data (ticker, interval, datetime, open, high, low, close, volume)
                    SELECT ticker, interval, datetime, open, high, low, close, volume FROM temp_stock_data
                ''')
                conn.commit()
        except Exception as e:
            print(f"Download failed: {e}")
            
    conn.close()

    combined = pd.concat([cached_df, new_df]) if not new_df.empty else cached_df
    if not combined.empty:
        combined = combined[~combined.index.duplicated(keep='last')].sort_index()
        if start:
            combined = combined[combined.index >= pd.to_datetime(start)]
        if end:
            combined = combined[combined.index <= pd.to_datetime(end)]
            
    return combined


def download_ohlcv_with_fallback(ticker, start, end, interval, fallback_periods=("730d", "365d", "180d", "90d", "60d"), progress_callback=None):
    msg = f"Checking local database cache for {ticker}, interval={interval}, start={start}, end={end} ..."
    print(msg)
    if progress_callback:
        try:
            progress_callback(msg)
        except Exception:
            pass
    try:
        df = download_ohlcv_basic(ticker=ticker, start=start, end=end, interval=interval, progress_callback=progress_callback)
        if not df.empty:
            msg = f"Loaded {len(df)} rows of {interval} data from local database!"
            print(msg)
            if progress_callback:
                try:
                    progress_callback(msg)
                except Exception:
                    pass
            return df
    except Exception as e:
        print(f"Local database load failed: {e}")

    if interval.lower() in {"1h", "60m", "30m", "15m", "5m", "1m"}:
        alt_intervals = [interval]
        if interval.lower() == "1h":
            alt_intervals.append("60m")
        elif interval.lower() == "60m":
            alt_intervals.append("1h")
        for alt in alt_intervals:
            for period in fallback_periods:
                try:
                    print(f"Trying fallback: interval={alt}, period={period} ...")
                    df = download_ohlcv_basic(ticker=ticker, interval=alt, period=period)
                    if not df.empty:
                        print(f"Fallback OK: rows={len(df)}")
                        return df
                except Exception as e:
                    print(f"Fallback failed: {e}")

    if interval.lower() in {"1d", "1wk"}:
        for period in fallback_periods:
            try:
                df = download_ohlcv_basic(ticker=ticker, interval=interval, period=period)
                if not df.empty:
                    return df
            except Exception:
                pass

    raise ValueError(f"No data downloaded for {ticker}, interval={interval}.")


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    df = ensure_datetime_index(df)
    out = pd.DataFrame({
        "open": df["open"].resample(rule).first(),
        "high": df["high"].resample(rule).max(),
        "low": df["low"].resample(rule).min(),
        "close": df["close"].resample(rule).last(),
        "volume": df["volume"].resample(rule).sum(),
    }).dropna()
    return ensure_datetime_index(out)


# ── Indicators & SMC features ──

def add_basic_indicators(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = ensure_datetime_index(df).copy()
    
    # 保留各時區自己的價格欄位，後續用於 W1 / D1 / H4 / H1 各週期 RR 計算
    df[f"{prefix}_open"] = df["open"]
    df[f"{prefix}_high"] = df["high"]
    df[f"{prefix}_low"] = df["low"]
    df[f"{prefix}_close"] = df["close"]

    # 使用 safe_close / safe_vol 避免新版 pandas pct_change() 在零值時拋 ZeroDivisionError
    safe_close = df["close"].replace(0, np.nan)
    safe_vol   = df["volume"].replace(0, np.nan)
    df[f"{prefix}_return_1"] = safe_close.pct_change().replace([np.inf, -np.inf], np.nan)
    df[f"{prefix}_return_5"] = safe_close.pct_change(5).replace([np.inf, -np.inf], np.nan)
    df[f"{prefix}_volume_change"] = safe_vol.pct_change().replace([np.inf, -np.inf], np.nan)
    df[f"{prefix}_sma_10"] = df["close"].rolling(10).mean()
    df[f"{prefix}_sma_20"] = df["close"].rolling(20).mean()
    df[f"{prefix}_sma_60"] = df["close"].rolling(60).mean()
    df[f"{prefix}_ma_gap_10"] = df["close"] / df[f"{prefix}_sma_10"] - 1
    df[f"{prefix}_ma_gap_20"] = df["close"] / df[f"{prefix}_sma_20"] - 1
    df[f"{prefix}_ma_gap_60"] = df["close"] / df[f"{prefix}_sma_60"] - 1
    df[f"{prefix}_rsi"] = RSIIndicator(close=df["close"], window=14).rsi()
    atr = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=14)
    df[f"{prefix}_atr"] = atr.average_true_range()
    df[f"{prefix}_atr_pct"] = df[f"{prefix}_atr"] / df["close"]
    macd = MACD(close=df["close"])
    df[f"{prefix}_macd"] = macd.macd()
    df[f"{prefix}_macd_signal"] = macd.macd_signal()
    df[f"{prefix}_macd_diff"] = macd.macd_diff()
    return df.replace([np.inf, -np.inf], np.nan)


def add_smc_features(df: pd.DataFrame, prefix: str, swing_window: int = 5, lookback_range: int = 60) -> pd.DataFrame:
    df = ensure_datetime_index(df).copy()
    shc = f"{prefix}_swing_high"
    slc = f"{prefix}_swing_low"
    lhc = f"{prefix}_last_swing_high"
    llc = f"{prefix}_last_swing_low"

    df[shc] = 0
    df[slc] = 0
    df[f"{prefix}_swing_high_event"] = 0
    df[f"{prefix}_swing_low_event"] = 0
    df[f"{prefix}_swing_high_version"] = 0
    df[f"{prefix}_swing_low_version"] = 0
    df[f"{prefix}_swing_high_replaced"] = 0
    df[f"{prefix}_swing_low_replaced"] = 0
    for i in range(swing_window, len(df) - swing_window):
        local_high = df["high"].iloc[i - swing_window:i + swing_window + 1].max()
        local_low = df["low"].iloc[i - swing_window:i + swing_window + 1].min()
        if df["high"].iloc[i] == local_high:
            df.iloc[i, df.columns.get_loc(shc)] = 1
            df.iloc[i, df.columns.get_loc(f"{prefix}_swing_high_event")] = 1
        if df["low"].iloc[i] == local_low:
            df.iloc[i, df.columns.get_loc(slc)] = 1
            df.iloc[i, df.columns.get_loc(f"{prefix}_swing_low_event")] = 1

    df[lhc] = np.nan
    df[llc] = np.nan
    df[f"{prefix}_active_swing_high"] = np.nan
    df[f"{prefix}_active_swing_low"] = np.nan
    last_high = last_low = np.nan
    last_high_ver = 0
    last_low_ver = 0
    for i in range(len(df)):
        if df[shc].iloc[i] == 1:
            if not pd.isna(last_high):
                df.iloc[i, df.columns.get_loc(f"{prefix}_swing_high_replaced")] = 1
            last_high_ver += 1
            last_high = df["high"].iloc[i]
        if df[slc].iloc[i] == 1:
            if not pd.isna(last_low):
                df.iloc[i, df.columns.get_loc(f"{prefix}_swing_low_replaced")] = 1
            last_low_ver += 1
            last_low = df["low"].iloc[i]
        df.iloc[i, df.columns.get_loc(lhc)] = last_high
        df.iloc[i, df.columns.get_loc(llc)] = last_low
        df.iloc[i, df.columns.get_loc(f"{prefix}_active_swing_high")] = last_high
        df.iloc[i, df.columns.get_loc(f"{prefix}_active_swing_low")] = last_low
        df.iloc[i, df.columns.get_loc(f"{prefix}_swing_high_version")] = last_high_ver
        df.iloc[i, df.columns.get_loc(f"{prefix}_swing_low_version")] = last_low_ver

    # BOS
    df[f"{prefix}_bos_bullish"] = ((df["close"] > df[lhc].shift(1)) & df[lhc].shift(1).notna()).astype(int)
    df[f"{prefix}_bos_bearish"] = ((df["close"] < df[llc].shift(1)) & df[llc].shift(1).notna()).astype(int)

    # Structure direction
    df[f"{prefix}_structure_direction"] = 0
    current_dir = 0
    for i in range(len(df)):
        if df[f"{prefix}_bos_bullish"].iloc[i] == 1:
            current_dir = 1
        elif df[f"{prefix}_bos_bearish"].iloc[i] == 1:
            current_dir = -1
        df.iloc[i, df.columns.get_loc(f"{prefix}_structure_direction")] = current_dir

    # CHOCH
    df[f"{prefix}_choch_bullish"] = ((df[f"{prefix}_structure_direction"].shift(1) == -1) & (df[f"{prefix}_bos_bullish"] == 1)).astype(int)
    df[f"{prefix}_choch_bearish"] = ((df[f"{prefix}_structure_direction"].shift(1) == 1) & (df[f"{prefix}_bos_bearish"] == 1)).astype(int)

    # Liquidity Sweep
    df[f"{prefix}_prev_high_20"] = df["high"].rolling(20).max().shift(1)
    df[f"{prefix}_prev_low_20"] = df["low"].rolling(20).min().shift(1)
    df[f"{prefix}_liquidity_sweep_high"] = ((df["high"] > df[f"{prefix}_prev_high_20"]) & (df["close"] < df[f"{prefix}_prev_high_20"])).astype(int)
    df[f"{prefix}_liquidity_sweep_low"] = ((df["low"] < df[f"{prefix}_prev_low_20"]) & (df["close"] > df[f"{prefix}_prev_low_20"])).astype(int)
    df[f"{prefix}_liquidity_sweep_bearish"] = df[f"{prefix}_liquidity_sweep_high"]
    df[f"{prefix}_liquidity_sweep_bullish"] = df[f"{prefix}_liquidity_sweep_low"]
    df[f"{prefix}_liquidity_sweep_tag"] = np.where(
        df[f"{prefix}_liquidity_sweep_bullish"] == 1,
        "Bullish Sweep",
        np.where(df[f"{prefix}_liquidity_sweep_bearish"] == 1, "Bearish Sweep", "None"),
    )

    # Premium / Discount
    df[f"{prefix}_range_high"] = df["high"].rolling(lookback_range).max()
    df[f"{prefix}_range_low"] = df["low"].rolling(lookback_range).min()
    df[f"{prefix}_range_position"] = (df["close"] - df[f"{prefix}_range_low"]) / (df[f"{prefix}_range_high"] - df[f"{prefix}_range_low"])
    df[f"{prefix}_premium_zone"] = (df[f"{prefix}_range_position"] > 0.5).astype(int)
    df[f"{prefix}_discount_zone"] = (df[f"{prefix}_range_position"] <= 0.5).astype(int)

    # FVG
    df[f"{prefix}_bullish_fvg"] = (df["low"] > df["high"].shift(2)).astype(int)
    df[f"{prefix}_bearish_fvg"] = (df["high"] < df["low"].shift(2)).astype(int)
    df[f"{prefix}_fvg_mid"] = np.where(
        df[f"{prefix}_bullish_fvg"] == 1,
        (df["low"] + df["high"].shift(2)) / 2.0,
        np.where(
            df[f"{prefix}_bearish_fvg"] == 1,
            (df["high"] + df["low"].shift(2)) / 2.0,
            np.nan,
        ),
    )

    # OB distance
    df[f"{prefix}_bullish_ob_price"] = np.nan
    df[f"{prefix}_bearish_ob_price"] = np.nan
    last_bull_ob = last_bear_ob = np.nan
    for i in range(1, len(df)):
        if df["close"].iloc[i - 1] < df["open"].iloc[i - 1]:
            last_bull_ob = df["low"].iloc[i - 1]
        if df["close"].iloc[i - 1] > df["open"].iloc[i - 1]:
            last_bear_ob = df["high"].iloc[i - 1]
        df.iloc[i, df.columns.get_loc(f"{prefix}_bullish_ob_price")] = last_bull_ob
        df.iloc[i, df.columns.get_loc(f"{prefix}_bearish_ob_price")] = last_bear_ob

    df[f"{prefix}_bullish_ob_distance"] = (df["close"] - df[f"{prefix}_bullish_ob_price"]) / df["close"]
    df[f"{prefix}_bearish_ob_distance"] = (df[f"{prefix}_bearish_ob_price"] - df["close"]) / df["close"]

    # SMC score
    df[f"{prefix}_smc_bull_score"] = (
        df[f"{prefix}_bos_bullish"] + df[f"{prefix}_choch_bullish"]
        + df[f"{prefix}_liquidity_sweep_low"] + df[f"{prefix}_discount_zone"]
        + df[f"{prefix}_bullish_fvg"]
    )
    df[f"{prefix}_smc_bear_score"] = (
        df[f"{prefix}_bos_bearish"] + df[f"{prefix}_choch_bearish"]
        + df[f"{prefix}_liquidity_sweep_high"] + df[f"{prefix}_premium_zone"]
        + df[f"{prefix}_bearish_fvg"]
    )
    df[f"{prefix}_smc_bias"] = df[f"{prefix}_smc_bull_score"] - df[f"{prefix}_smc_bear_score"]

    return df.replace([np.inf, -np.inf], np.nan)


def add_library_smc_features(df: pd.DataFrame, prefix: str, swing_length: int = 50) -> pd.DataFrame:
    """
    Add upstream smartmoneyconcepts outputs alongside local engineered SMC features.
    """
    if df.empty:
        return df

    out = df.copy()
    # Force cast to float64 to prevent dtype mismatch or nullable types causing groupby cummax issues
    ohlc = out[["open", "high", "low", "close", "volume"]].astype("float64").copy()

    # Define fallback DataFrames with NaNs
    swing = pd.DataFrame({"HighLow": np.nan, "Level": np.nan}, index=ohlc.index)
    fvg = pd.DataFrame({"FVG": np.nan, "Top": np.nan, "Bottom": np.nan, "MitigatedIndex": np.nan}, index=ohlc.index)
    bos = pd.DataFrame({"BOS": np.nan, "CHOCH": np.nan, "Level": np.nan, "BrokenIndex": np.nan}, index=ohlc.index)
    ob = pd.DataFrame({"OB": np.nan, "Top": np.nan, "Bottom": np.nan, "OBVolume": np.nan, "MitigatedIndex": np.nan, "Percentage": np.nan}, index=ohlc.index)
    liquidity = pd.DataFrame({"Liquidity": np.nan, "Level": np.nan, "End": np.nan, "Swept": np.nan}, index=ohlc.index)
    prev_hl = pd.DataFrame({"PreviousHigh": np.nan, "PreviousLow": np.nan, "BrokenHigh": np.nan, "BrokenLow": np.nan}, index=ohlc.index)
    retr = pd.DataFrame({"Direction": np.nan, "CurrentRetracement%": np.nan, "DeepestRetracement%": np.nan}, index=ohlc.index)

    # Safely compute features
    try:
        swing = smc.swing_highs_lows(ohlc, swing_length=swing_length)
    except Exception as e:
        print(f"Warning: smc.swing_highs_lows failed: {e}")

    try:
        fvg = smc.fvg(ohlc, join_consecutive=False)
    except Exception as e:
        print(f"Warning: smc.fvg failed: {e}")

    try:
        bos = smc.bos_choch(ohlc, swing)
    except Exception as e:
        print(f"Warning: smc.bos_choch failed: {e}")

    try:
        ob = smc.ob(ohlc, swing)
    except Exception as e:
        print(f"Warning: smc.ob failed: {e}")

    try:
        liquidity = smc.liquidity(ohlc, swing)
    except Exception as e:
        print(f"Warning: smc.liquidity failed: {e}")

    try:
        prev_hl = smc.previous_high_low(ohlc)
    except Exception as e:
        print(f"Warning: smc.previous_high_low failed: {e}")

    try:
        retr = smc.retracements(ohlc, swing)
    except Exception as e:
        print(f"Warning: smc.retracements failed: {e}")

    out[f"{prefix}_lib_swing_highlow"] = swing["HighLow"].astype(float).values
    out[f"{prefix}_lib_swing_level"] = swing["Level"].astype(float).values
    out[f"{prefix}_lib_fvg"] = fvg["FVG"].astype(float).values
    out[f"{prefix}_lib_fvg_top"] = fvg["Top"].astype(float).values
    out[f"{prefix}_lib_fvg_bottom"] = fvg["Bottom"].astype(float).values
    out[f"{prefix}_lib_fvg_mitigated_index"] = fvg["MitigatedIndex"].astype(float).values
    out[f"{prefix}_lib_bos"] = bos["BOS"].astype(float).values
    out[f"{prefix}_lib_choch"] = bos["CHOCH"].astype(float).values
    out[f"{prefix}_lib_bos_level"] = bos["Level"].astype(float).values
    out[f"{prefix}_lib_bos_broken_index"] = bos["BrokenIndex"].astype(float).values
    out[f"{prefix}_lib_ob"] = ob["OB"].astype(float).values
    out[f"{prefix}_lib_ob_top"] = ob["Top"].astype(float).values
    out[f"{prefix}_lib_ob_bottom"] = ob["Bottom"].astype(float).values
    out[f"{prefix}_lib_ob_volume"] = ob["OBVolume"].astype(float).values
    out[f"{prefix}_lib_ob_mitigated_index"] = ob["MitigatedIndex"].astype(float).values
    out[f"{prefix}_lib_ob_strength"] = ob["Percentage"].astype(float).values
    out[f"{prefix}_lib_liquidity"] = liquidity["Liquidity"].astype(float).values
    out[f"{prefix}_lib_liquidity_level"] = liquidity["Level"].astype(float).values
    out[f"{prefix}_lib_liquidity_end"] = liquidity["End"].astype(float).values
    out[f"{prefix}_lib_liquidity_swept"] = liquidity["Swept"].astype(float).values
    out[f"{prefix}_lib_liquidity_sweep_tag"] = np.where(
        out[f"{prefix}_lib_liquidity"] == 1,
        "Bullish Liquidity",
        np.where(out[f"{prefix}_lib_liquidity"] == -1, "Bearish Liquidity", "None"),
    )

    if isinstance(prev_hl, pd.DataFrame):
        for col in prev_hl.columns:
            out[f"{prefix}_lib_prev_{col.lower()}"] = prev_hl[col].astype(float).values

    if isinstance(retr, pd.DataFrame):
        for col in retr.columns:
            out[f"{prefix}_lib_retr_{col.lower()}"] = retr[col].astype(float).values

    return out



def prepare_timeframe_features(df, prefix, cfg):
    df = ensure_datetime_index(df)
    df = add_basic_indicators(df, prefix=prefix)
    df = add_smc_features(df, prefix=prefix, swing_window=cfg.swing_window, lookback_range=cfg.lookback_range)
    df = add_library_smc_features(df, prefix=prefix, swing_length=cfg.swing_window)
    return df


# ── MTF alignment ──

def select_prefixed_feature_columns(df, prefix):
    exclude = {"open", "high", "low", "close", "volume"}
    return [c for c in df.columns if c.startswith(f"{prefix}_") and c not in exclude]


def merge_asof_higher_tf(base_df, higher_df, higher_feature_cols):
    base = reset_datetime_index(base_df)
    higher = higher_df[higher_feature_cols].copy()
    higher = reset_datetime_index(higher)
    base = base.drop_duplicates(subset=["datetime"]).sort_values("datetime")
    higher = higher.drop_duplicates(subset=["datetime"]).sort_values("datetime")
    merged = pd.merge_asof(base, higher, on="datetime", direction="backward")
    merged = merged.set_index("datetime")
    merged.index.name = None
    return merged


def add_mtf_confluence_features(df):
    df = df.copy()
    df["mtf_bullish_score"] = (
        3.0 * (df["w1_smc_bias"] > 0).astype(int)
        + 2.0 * (df["d1_smc_bias"] > 0).astype(int)
        + 1.5 * (df["h4_smc_bias"] > 0).astype(int)
        + 1.0 * (df["h1_smc_bias"] > 0).astype(int)
    )
    df["mtf_bearish_score"] = (
        3.0 * (df["w1_smc_bias"] < 0).astype(int)
        + 2.0 * (df["d1_smc_bias"] < 0).astype(int)
        + 1.5 * (df["h4_smc_bias"] < 0).astype(int)
        + 1.0 * (df["h1_smc_bias"] < 0).astype(int)
    )
    df["mtf_confluence_score"] = df["mtf_bullish_score"] - df["mtf_bearish_score"]
    df["mtf_conflict"] = (
        ((df["w1_smc_bias"] > 0) & (df["h1_smc_bias"] < 0))
        | ((df["w1_smc_bias"] < 0) & (df["h1_smc_bias"] > 0))
        | ((df["d1_smc_bias"] > 0) & (df["h1_smc_bias"] < 0))
        | ((df["d1_smc_bias"] < 0) & (df["h1_smc_bias"] > 0))
    ).astype(int)
    df["mtf_all_bullish"] = ((df["w1_smc_bias"] > 0) & (df["d1_smc_bias"] > 0) & (df["h4_smc_bias"] > 0) & (df["h1_smc_bias"] > 0)).astype(int)
    df["mtf_all_bearish"] = ((df["w1_smc_bias"] < 0) & (df["d1_smc_bias"] < 0) & (df["h4_smc_bias"] < 0) & (df["h1_smc_bias"] < 0)).astype(int)
    df["higher_tf_bullish"] = ((df["w1_smc_bias"] > 0) & (df["d1_smc_bias"] > 0)).astype(int)
    df["higher_tf_bearish"] = ((df["w1_smc_bias"] < 0) & (df["d1_smc_bias"] < 0)).astype(int)
    return df


def add_pd_validity_features(df: pd.DataFrame, prefixes: Tuple[str, ...] = ("w1", "d1", "h4", "h1")) -> pd.DataFrame:
    """
    Mark PD-array entries as valid only while current price has not crossed
    the relevant PD zone from the prior bar to the current bar.
    """
    df = df.copy()
    prev_close = df["close"].shift(1)
    curr_close = df["close"]

    for prefix in prefixes:
        swing_low = df[f"{prefix}_last_swing_low"] if f"{prefix}_last_swing_low" in df.columns else df["low"]
        swing_high = df[f"{prefix}_last_swing_high"] if f"{prefix}_last_swing_high" in df.columns else df["high"]
        fvg_top = df[f"{prefix}_fvg_top"] if f"{prefix}_fvg_top" in df.columns else swing_high
        fvg_bottom = df[f"{prefix}_fvg_bottom"] if f"{prefix}_fvg_bottom" in df.columns else swing_low

        zone_low = pd.concat([swing_low, fvg_bottom], axis=1).min(axis=1)
        zone_high = pd.concat([swing_high, fvg_top], axis=1).max(axis=1)

        crossed = (
            ((prev_close <= zone_high) & (curr_close >= zone_low))
            | ((prev_close >= zone_low) & (curr_close <= zone_high))
        )
        df[f"{prefix}_pd_valid"] = (~crossed & zone_high.notna() & zone_low.notna()).astype(int)

    return df

def add_risk_reward_features_by_timeframe(
    df: pd.DataFrame,
    prefixes: Tuple[str, ...] = ("w1", "d1", "h4", "h1"),
    atr_multiplier: float = 1.5,
    target_rr: float = 2.0,
    swing_buffer_pct: float = 0.002,
    min_rr_threshold: float = 1.5,
) -> pd.DataFrame:
    """
    建立 W1 / D1 / H4 / H1 各週期 Risk Reward Ratio 指標。
    """
    df = df.copy()

    for prefix in prefixes:
        entry_col = "close" if prefix == "h1" else f"{prefix}_close"
        atr_col = f"{prefix}_atr"
        swing_low_col = f"{prefix}_last_swing_low"
        swing_high_col = f"{prefix}_last_swing_high"

        rr_entry_prices = []
        rr_stop_prices = []
        rr_take_profit_prices = []
        rr_risk_pcts = []
        rr_reward_pcts = []
        rr_ratios = []
        rr_valids = []
        rr_quality_scores = []
        rr_take_profit_basis = []

        for _, row in df.iterrows():
            entry_price = row.get(entry_col, np.nan)
            atr_value = row.get(atr_col, np.nan)
            swing_low = row.get(swing_low_col, np.nan)
            swing_high = row.get(swing_high_col, np.nan)

            if pd.isna(entry_price) or float(entry_price) <= 0:
                rr_entry_prices.append(np.nan)
                rr_stop_prices.append(np.nan)
                rr_take_profit_prices.append(np.nan)
                rr_risk_pcts.append(np.nan)
                rr_reward_pcts.append(np.nan)
                rr_ratios.append(0.0)
                rr_valids.append(0)
                rr_quality_scores.append(0.0)
                rr_take_profit_basis.append("Invalid entry price")
                continue

            entry_price = float(entry_price)
            stop_candidates = []

            # ATR stop
            if not pd.isna(atr_value) and float(atr_value) > 0:
                atr_stop = entry_price - atr_multiplier * float(atr_value)
                if atr_stop < entry_price:
                    stop_candidates.append(atr_stop)

            # Swing low stop
            if not pd.isna(swing_low) and float(swing_low) < entry_price:
                stop_candidates.append(float(swing_low) * (1 - swing_buffer_pct))

            if not stop_candidates:
                rr_entry_prices.append(entry_price)
                rr_stop_prices.append(np.nan)
                rr_take_profit_prices.append(np.nan)
                rr_risk_pcts.append(np.nan)
                rr_reward_pcts.append(np.nan)
                rr_ratios.append(0.0)
                rr_valids.append(0)
                rr_quality_scores.append(0.0)
                rr_take_profit_basis.append("No valid stop-loss candidate")
                continue

            # 選擇最接近 entry 且低於 entry 的停損
            stop_loss_price = max(stop_candidates)
            risk_per_share = entry_price - stop_loss_price

            if risk_per_share <= 0:
                rr_entry_prices.append(entry_price)
                rr_stop_prices.append(np.nan)
                rr_take_profit_prices.append(np.nan)
                rr_risk_pcts.append(np.nan)
                rr_reward_pcts.append(np.nan)
                rr_ratios.append(0.0)
                rr_valids.append(0)
                rr_quality_scores.append(0.0)
                rr_take_profit_basis.append("Invalid stop-loss")
                continue

            # 預設使用 target RR 計算停利
            rr_take_profit = entry_price + risk_per_share * target_rr
            take_profit_price = rr_take_profit
            basis = f"Target RR {target_rr:.1f}x"

            # 若該週期上方最近 swing high 的 RR 合理，優先用結構壓力當停利
            if not pd.isna(swing_high) and float(swing_high) > entry_price:
                structure_rr = (float(swing_high) - entry_price) / risk_per_share
                if structure_rr >= 1.2:
                    take_profit_price = float(swing_high)
                    basis = f"{prefix.upper()} swing high / resistance"
                else:
                    basis = f"Target RR {target_rr:.1f}x; {prefix.upper()} resistance RR too low"

            reward_per_share = take_profit_price - entry_price
            rr_ratio = reward_per_share / risk_per_share if risk_per_share > 0 else 0.0
            risk_pct = risk_per_share / entry_price
            reward_pct = reward_per_share / entry_price
            rr_valid = 1 if rr_ratio >= min_rr_threshold else 0
            rr_quality_score = np.clip(
                (rr_ratio - min_rr_threshold) / max(3.0 - min_rr_threshold, 1e-8),
                0,
                1,
            )

            rr_entry_prices.append(entry_price)
            rr_stop_prices.append(stop_loss_price)
            rr_take_profit_prices.append(take_profit_price)
            rr_risk_pcts.append(risk_pct)
            rr_reward_pcts.append(reward_pct)
            rr_ratios.append(rr_ratio)
            rr_valids.append(rr_valid)
            rr_quality_scores.append(rr_quality_score)
            rr_take_profit_basis.append(basis)

        df[f"{prefix}_rr_entry_price"] = rr_entry_prices
        df[f"{prefix}_rr_stop_loss_price"] = rr_stop_prices
        df[f"{prefix}_rr_take_profit_price"] = rr_take_profit_prices
        df[f"{prefix}_rr_risk_pct"] = rr_risk_pcts
        df[f"{prefix}_rr_reward_pct"] = rr_reward_pcts
        df[f"{prefix}_rr_ratio"] = rr_ratios
        df[f"{prefix}_rr_valid"] = rr_valids
        df[f"{prefix}_rr_quality_score"] = rr_quality_scores
        df[f"{prefix}_rr_take_profit_basis"] = rr_take_profit_basis

    # 保留原本 rr_* 欄位，全部對應到 H1 RR
    df["rr_entry_price"] = df["h1_rr_entry_price"]
    df["rr_stop_loss_price"] = df["h1_rr_stop_loss_price"]
    df["rr_take_profit_price"] = df["h1_rr_take_profit_price"]
    df["rr_risk_pct"] = df["h1_rr_risk_pct"]
    df["rr_reward_pct"] = df["h1_rr_reward_pct"]
    df["rr_ratio"] = df["h1_rr_ratio"]
    df["rr_valid"] = df["h1_rr_valid"]
    df["rr_quality_score"] = df["h1_rr_quality_score"]

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def build_pd_arrays_table(df: pd.DataFrame, prefixes: Tuple[str, ...] = ("w1", "d1", "h4", "h1")) -> pd.DataFrame:
    """
    Build a compact PD arrays table for the latest visible timeframe snapshot.
    Includes the full SMC feature bundle per timeframe so Step 1 can serve as
    the market-structure source of truth for Step 2 and Step 4.
    """
    latest = df.iloc[-1]
    latest_ts = latest.get("datetime", latest.get("date", latest.name if hasattr(latest, "name") else pd.NaT))
    latest_ts = pd.Timestamp(latest_ts) if pd.notna(latest_ts) else pd.NaT
    timestamp_str = latest_ts.strftime("%Y-%m-%d %H:%M") if pd.notna(latest_ts) else ""
    close_val = latest.get("close", np.nan)
    rows = []
    for prefix in prefixes:
        row = {
            "timeframe": prefix.upper(),
            "timestamp": timestamp_str,
            "close_price": float(close_val) if pd.notna(close_val) else np.nan,
        }
        feature_keys = [
            "open", "high", "low", "close",
            "return_1", "return_5", "volume_change",
            "ma_gap_10", "ma_gap_20", "ma_gap_60",
            "rsi", "atr", "atr_pct", "macd_diff",
            "range_position", "premium_zone", "discount_zone",
            "previous_high", "previous_low",
            "last_swing_high", "last_swing_low",
            "swing_high_event", "swing_low_event",
            "swing_high_version", "swing_low_version",
            "swing_high_replaced", "swing_low_replaced",
            "active_swing_high", "active_swing_low",
            "bos_bullish", "bos_bearish",
            "choch_bullish", "choch_bearish",
            "liquidity_sweep_high", "liquidity_sweep_low",
            "bullish_fvg", "bearish_fvg",
            "fvg_mid", "fvg_top", "fvg_bottom",
            "bullish_ob", "bearish_ob",
            "bullish_ob_price", "bearish_ob_price",
            "bullish_ob_distance", "bearish_ob_distance",
            "structure_direction", "smc_bull_score", "smc_bear_score", "smc_bias",
            "pd_valid",
            "rr_entry_price", "rr_stop_loss_price", "rr_take_profit_price",
            "rr_risk_pct", "rr_reward_pct", "rr_ratio", "rr_valid", "rr_quality_score", "rr_take_profit_basis",
        ]
        for key in feature_keys:
            value = latest.get(f"{prefix}_{key}", np.nan)
            if pd.isna(value):
                row[key] = np.nan
            else:
                row[key] = float(value) if isinstance(value, (int, float, np.integer, np.floating)) else value
        # Backward-compatible aliases for downstream UI and review logic.
        row["swing_high"] = row.get("last_swing_high", np.nan)
        row["swing_low"] = row.get("last_swing_low", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ── Data split & standardization ──

def split_data_time_order(df, cfg):
    n = len(df)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def fit_standardizer(train_df, feature_cols):
    mean = train_df[feature_cols].mean()
    std = train_df[feature_cols].std().replace(0, 1)
    return mean, std


def apply_standardizer(df, feature_cols, mean, std):
    df = df.copy()
    df[feature_cols] = (df[feature_cols] - mean) / std
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)
    return df


# ── Full MTF pipeline ──

def build_mtf_dataset(df_h1_raw, df_d1_raw, cfg):
    """Build W1+D1+H4+H1 MTF dataset from raw H1 and D1 data (V2)."""
    df_h1_raw = ensure_datetime_index(df_h1_raw)
    df_d1_raw = ensure_datetime_index(df_d1_raw)
    df_h4_raw = resample_ohlcv(df_h1_raw, "4h")
    df_w1_raw = resample_ohlcv(df_d1_raw, "1W")

    df_h1_feat = prepare_timeframe_features(df_h1_raw, "h1", cfg)
    df_h4_feat = prepare_timeframe_features(df_h4_raw, "h4", cfg)
    df_d1_feat = prepare_timeframe_features(df_d1_raw, "d1", cfg)
    df_w1_feat = prepare_timeframe_features(df_w1_raw, "w1", cfg)

    h4_cols = select_prefixed_feature_columns(df_h4_feat, "h4")
    d1_cols = select_prefixed_feature_columns(df_d1_feat, "d1")
    w1_cols = select_prefixed_feature_columns(df_w1_feat, "w1")

    out = merge_asof_higher_tf(df_h1_feat, df_h4_feat, h4_cols)
    out = merge_asof_higher_tf(out, df_d1_feat, d1_cols)
    out = merge_asof_higher_tf(out, df_w1_feat, w1_cols)
    out = out.replace([np.inf, -np.inf], np.nan)
    out = add_mtf_confluence_features(out)
    
    out = add_pd_validity_features(out, prefixes=("w1", "d1", "h4", "h1"))
    
    # NEW IN V2
    out = add_risk_reward_features_by_timeframe(
        out,
        prefixes=("w1", "d1", "h4", "h1"),
        atr_multiplier=cfg.rr_atr_multiplier,
        target_rr=cfg.rr_target,
        swing_buffer_pct=cfg.rr_swing_buffer_pct,
        min_rr_threshold=cfg.min_rr_threshold,
    )
    
    out = out.replace([np.inf, -np.inf], np.nan)
    anchor_cols = [c for c in ["datetime", "close"] if c in out.columns]
    if anchor_cols:
        out = out.dropna(subset=anchor_cols)
    fill_cols = [c for c in out.columns if c not in anchor_cols]
    if fill_cols:
        out[fill_cols] = out[fill_cols].ffill().bfill().fillna(0)
    return out


def download_and_build_mtf(cfg, progress_callback=None):
    """Download data and build full MTF dataset."""
    if progress_callback:
        progress_callback("Checking local database cache for H1 data...")
    df_h1_raw = download_ohlcv_with_fallback(
        ticker=cfg.ticker, start=cfg.start_date, end=cfg.end_date,
        interval=cfg.base_interval, fallback_periods=cfg.intraday_fallback_periods,
        progress_callback=progress_callback
    )
    
    if df_h1_raw is None or len(df_h1_raw) == 0:
        raise ValueError(f"Failed to download H1 raw data for {cfg.ticker}. Please check if the Ticker is valid.")

    daily_start = str((df_h1_raw.index.min() - pd.Timedelta(days=cfg.daily_extra_days)).date())
    daily_end = str((df_h1_raw.index.max() + pd.Timedelta(days=2)).date())

    if progress_callback:
        progress_callback("Checking local database cache for D1 data...")
    df_d1_raw = download_ohlcv_with_fallback(
        ticker=cfg.ticker, start=daily_start, end=daily_end,
        interval="1d", fallback_periods=("10y", "5y", "2y", "1y"),
        progress_callback=progress_callback
    )

    # ── W1 歷史資料預檢（快速失敗，避免等完整 MTF 計算後才報錯）──
    df_w1_check = resample_ohlcv(df_d1_raw, "1W")
    w1_bars = len(df_w1_check)
    if w1_bars < 60:
        d1_listing = df_d1_raw.index.min().date()
        min_end_date = (df_d1_raw.index.min() + pd.Timedelta(weeks=60)).date()
        raise ValueError(
            f"W1 history too short: only {w1_bars} weekly bars (need ≥ 60, ≈14 months).\n"
            f"  D1 data starts: {d1_listing}\n\n"
            f"Suggested fix:\n"
            f"  ✦ Keep this stock → set End Date to at least {min_end_date}\n"
            f"  ✦ Or choose a stock listed before "
            f"{(df_h1_raw.index.max() - pd.Timedelta(weeks=60)).date()}"
        )

    if progress_callback:
        progress_callback(f"Building MTF features (V2)... (W1: {w1_bars} bars ✓)")
    mtf_df = build_mtf_dataset(df_h1_raw, df_d1_raw, cfg)

    if len(mtf_df) == 0:
        h1_start = df_h1_raw.index.min().date()
        d1_start = df_d1_raw.index.min().date()
        raise ValueError(
            f"MTF dataset is empty after feature calculation and NaN removal.\n"
            f"  H1 data: {h1_start} ~ {df_h1_raw.index.max().date()} ({len(df_h1_raw)} bars)\n"
            f"  D1 data: {d1_start} ~ {df_d1_raw.index.max().date()} ({len(df_d1_raw)} bars)\n"
            f"  W1 bars: {w1_bars}\n"
            f"This may indicate gaps or insufficient density in the H1 data."
        )

    missing = [c for c in FEATURE_COLUMNS if c not in mtf_df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    return mtf_df, df_h1_raw, df_d1_raw


# ── Legacy compat for app.py SMC chart (smartmoneyconcepts) ──

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def prepare_data_for_chart(df: pd.DataFrame, rolling_window: int) -> pd.DataFrame:
    """Prepare data with smartmoneyconcepts features for chart display only."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    try:
        from smartmoneyconcepts import smc
        df_smc = df.copy()
        # Force cast to float64 to prevent pandas nullable types or object dtype causing groupby cummax issues
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df_smc.columns:
                df_smc[col] = df_smc[col].astype("float64")
        shl = smc.swing_highs_lows(df_smc)
        fvg = smc.fvg(df_smc)
        ob = smc.ob(df_smc, shl)
        liq = smc.liquidity(df_smc, shl)
        phl = smc.previous_high_low(df_smc)
        df["fvg"] = fvg["FVG"].fillna(0)
        df["fvg_top"] = fvg["Top"]
        df["fvg_bottom"] = fvg["Bottom"]
        df["ob"] = ob["OB"].fillna(0)
        df["ob_top"] = ob["Top"]
        df["ob_bottom"] = ob["Bottom"]
        df["liq_swept"] = liq["Swept"].fillna(0)
        df["liq_level"] = liq["Level"]
        df["old_high"] = phl["PreviousHigh"].ffill().fillna(df["high"])
        df["old_low"] = phl["PreviousLow"].ffill().fillna(df["low"])
        df["dist_old_high"] = (df["old_high"] - df["close"]) / df["close"] * 100
        df["dist_old_low"] = (df["close"] - df["old_low"]) / df["close"] * 100
    except Exception as e:
        print(f"Warning: SMC features calculation for chart failed: {e}")
        df["fvg"] = 0
        df["fvg_top"] = np.nan
        df["fvg_bottom"] = np.nan
        df["ob"] = 0
        df["ob_top"] = np.nan
        df["ob_bottom"] = np.nan
        df["liq_swept"] = 0
        df["liq_level"] = np.nan
        df["old_high"] = df["high"].cummax()
        df["old_low"] = df["low"].cummin()
        df["dist_old_high"] = (df["old_high"] - df["close"]) / df["close"] * 100
        df["dist_old_low"] = (df["close"] - df["old_low"]) / df["close"] * 100

    df["range_high"] = df["high"].rolling(rolling_window).max()
    df["range_low"] = df["low"].rolling(rolling_window).min()
    denom = (df["range_high"] - df["range_low"]).replace(0, np.nan)
    df["pd_pos"] = ((df["close"] - df["range_low"]) / denom).clip(0.0, 1.0)
    df["is_premium"] = (df["pd_pos"] > 0.5).astype(int)
    df["is_discount"] = (df["pd_pos"] < 0.5).astype(int)

    fill_cols = ["range_high", "range_low", "pd_pos"]
    for col in fill_cols:
        df[col] = df[col].bfill().fillna(0)

    df = df.dropna(subset=["date", "close"]).reset_index(drop=True)
    return df
