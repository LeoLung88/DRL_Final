"""
HW_Final — 輕量化 SMC & DQN 交易決策平台
後端一次性完整執行：資料下載 → SMC 特徵 → DQN 訓練/推論 → 結果渲染
前端只呈現：K 線走勢圖 + DQN 決策面板
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# ── Page Config (必須第一行) ──
st.set_page_config(
    page_title="SMC & DQN 決策平台",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

# ── Custom CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0d0d0d 0%, #111827 50%, #0d1117 100%);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #0d1117 100%);
    border-right: 1px solid #1f2937;
}

[data-testid="stSidebar"] .stMarkdown h2 {
    color: #60a5fa;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
    border: 1px solid #374151;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px rgba(0,0,0,0.5);
}
.metric-label {
    font-size: 12px;
    color: #6b7280;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 8px;
}
.metric-value {
    font-size: 26px;
    font-weight: 700;
    color: #f9fafb;
}
.metric-value.green { color: #10b981; }
.metric-value.red   { color: #ef4444; }
.metric-value.blue  { color: #60a5fa; }
.metric-value.yellow { color: #f59e0b; }

/* Action hero */
.action-hero {
    background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
    border-radius: 16px;
    padding: 28px 32px;
    border-left: 6px solid;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5);
}
.action-label { font-size: 13px; color: #6b7280; font-weight: 500; letter-spacing: 0.05em; }
.action-value { font-size: 52px; font-weight: 800; line-height: 1.1; margin-top: 8px; }

/* Section headers */
.section-header {
    font-size: 18px;
    font-weight: 600;
    color: #e5e7eb;
    margin: 28px 0 16px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid #1f2937;
}

/* Q-value bar label */
.qval-label { font-size: 11px; color: #9ca3af; }

/* Spinner overlay */
div[data-testid="stSpinner"] { color: #60a5fa; }

/* Info/success boxes */
.stAlert { border-radius: 10px; border: none; }
</style>
""", unsafe_allow_html=True)

# ── Backend Imports ──
from config import Config, ACTION_NAMES, ACTION_NAMES_DQN_ON_BUY, ACTION_POSITION_RATIOS, ACTION_POSITION_RATIOS_DQN_ON_BUY
from agent.dqn_agent import DQNAgent
from env.trading_env_v2 import MTFTradingEnvV2, make_env_v2
from utils.data_utils_v2 import (
    FEATURE_COLUMNS, set_seed,
    download_and_build_mtf,
    split_data_time_order, fit_standardizer, apply_standardizer,
)
from utils.metrics import calculate_metrics


# ════════════════════════════════════════════════════════
# Backend: 訓練 Pipeline
# ════════════════════════════════════════════════════════

def run_episode(env: MTFTradingEnvV2, agent: DQNAgent, training: bool = True) -> dict:
    state = env.reset()
    total_reward = 0.0
    losses = []

    while True:
        action = agent.select_action(state, training=training)
        next_state, reward, done, info = env.step(action)
        total_reward += reward

        if training:
            rr_threshold = float(getattr(env, "training_rr_threshold", 2.0))
            rr_ratio = float(info.get("rr_ratio", 0.0) or 0.0)
            rr_valid = bool(int(info.get("rr_valid", 0) or 0))
            if rr_valid and rr_ratio >= rr_threshold:
                agent.replay_buffer.push(state, action, reward, next_state, done)
            loss = agent.update()
            if loss is not None:
                losses.append(loss)

        state = next_state
        if done:
            break

    return {
        "total_reward": total_reward,
        "final_value": env.portfolio_value,
        "total_return": env.portfolio_value / env.initial_cash - 1.0,
        "avg_loss": np.mean(losses) if losses else np.nan,
        "trades": len(env.trades),
    }


def train_agent(train_df, val_df, cfg: Config, progress_bar=None, status_text=None):
    train_env = make_env_v2(train_df, cfg)
    val_env = make_env_v2(val_df, cfg)
    state_dim = train_env.reset().shape[0]
    action_dim = train_env.action_size
    agent = DQNAgent(state_dim, action_dim, cfg)

    best_val_return = -np.inf
    best_state_dict = None
    stale_epochs = 0
    logs = []

    for ep in range(1, cfg.episodes + 1):
        train_result = run_episode(train_env, agent, training=True)
        val_result = run_episode(val_env, agent, training=False)
        agent.decay_epsilon()

        if val_result["total_return"] > best_val_return + cfg.early_stop_min_delta:
            best_val_return = val_result["total_return"]
            best_state_dict = {k: v.detach().cpu().clone() for k, v in agent.policy_net.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        logs.append({
            "episode": ep,
            "epsilon": agent.epsilon,
            "train_return": train_result["total_return"],
            "val_return": val_result["total_return"],
            "avg_loss": train_result["avg_loss"],
        })

        if progress_bar is not None:
            progress_bar.progress(ep / cfg.episodes)
        if status_text is not None:
            status_text.text(
                f"訓練中… EP {ep}/{cfg.episodes} | "
                f"Train: {train_result['total_return']:.2%} | "
                f"Val: {val_result['total_return']:.2%} | "
                f"ε={agent.epsilon:.3f}"
            )

        if cfg.early_stop_enabled and stale_epochs >= cfg.early_stop_patience:
            if status_text is not None:
                status_text.text(f"⚡ Early stop at EP {ep} | best_val={best_val_return:.2%}")
            break

    if best_state_dict is not None:
        agent.policy_net.load_state_dict(best_state_dict)
        agent.target_net.load_state_dict(best_state_dict)

    return agent, pd.DataFrame(logs)


def run_backtest(env: MTFTradingEnvV2, agent: DQNAgent) -> dict:
    state = env.reset()
    actions = []
    q_records = []
    action_names = getattr(env, "action_names", ACTION_NAMES)
    action_ratios = getattr(env, "action_position_ratios", ACTION_POSITION_RATIOS)

    while True:
        q_values = agent.get_q_values(state)
        action = int(np.argmax(q_values))
        next_state, reward, done, info = env.step(action)

        actions.append({
            "step": env.step_idx,
            "datetime": env.df.loc[env.step_idx, "datetime"],
            "action": action,
            "action_name": action_names[action],
            "target_ratio": action_ratios[action],
            "portfolio_value": info["portfolio_value"],
            "period_return": info["period_return"],
            "drawdown": info["drawdown"],
        })
        q_records.append(q_values)
        state = next_state
        if done:
            break

    equity_df = pd.DataFrame(env.equity_curve)
    actions_df = pd.DataFrame(actions)
    trades_df = pd.DataFrame(env.trades)
    q_df = pd.DataFrame(q_records, columns=[f"Q_{action_names[i]}" for i in range(len(action_names))])
    metrics = calculate_metrics(equity_df, trades_df, env.initial_cash)

    if not trades_df.empty:
        pairs = []
        cur_buy = None
        for _, row in trades_df.iterrows():
            if str(row.get("type", "")).upper() == "BUY":
                cur_buy = row
            elif str(row.get("type", "")).upper() == "SELL" and cur_buy is not None:
                bp = float(cur_buy.get("price", 0))
                sp = float(row.get("price", 0))
                pairs.append(sp > bp)
                cur_buy = None
        metrics["win_count"] = int(sum(pairs))
        metrics["loss_count"] = int(len(pairs) - sum(pairs))
        metrics["trade_pair_count"] = int(len(pairs))
    else:
        metrics.update({"win_count": 0, "loss_count": 0, "trade_pair_count": 0})

    return {"equity_df": equity_df, "actions_df": actions_df, "trades_df": trades_df, "q_df": q_df, "metrics": metrics}


def get_latest_recommendation(agent: DQNAgent, mtf_df: pd.DataFrame, cfg: Config,
                               feature_mean: pd.Series, feature_std: pd.Series) -> dict:
    """從最新的 MTF 資料中取出最後一筆狀態，推論 DQN 動作。"""
    from utils.data_utils_v2 import apply_standardizer
    latest_scaled = apply_standardizer(mtf_df, FEATURE_COLUMNS, feature_mean, feature_std)
    lookback = cfg.state_lookback
    window_scaled = latest_scaled.iloc[-lookback:].copy()
    window_raw = mtf_df.iloc[-lookback:].copy()

    history = window_scaled[FEATURE_COLUMNS].values.astype(np.float32)
    if history.shape[0] < lookback:
        pad = np.repeat(history[:1], lookback - history.shape[0], axis=0) if history.shape[0] > 0 else np.zeros((lookback, len(FEATURE_COLUMNS)), dtype=np.float32)
        history = np.vstack([pad, history]) if history.shape[0] > 0 else pad

    latest_row = window_raw.iloc[-1]
    price = float(latest_row["close"])
    cash_ratio = 1.0
    position_ratio = 0.0
    unrealized_pnl = 0.0
    rr_features = np.array([
        float(latest_row.get("h1_rr_risk_pct", 0.0) or 0.0),
        float(latest_row.get("h1_rr_reward_pct", 0.0) or 0.0),
        float(latest_row.get("h1_rr_ratio", 0.0) or 0.0),
        float(latest_row.get("h1_rr_valid", 0.0) or 0.0),
    ], dtype=np.float32)
    portfolio_features = np.array([cash_ratio, position_ratio, unrealized_pnl, *rr_features], dtype=np.float32)
    state = np.concatenate([history.reshape(-1), portfolio_features])

    # Align state dim to model
    try:
        expected_dim = int(agent.policy_net.net[0].in_features)
        if state.shape[0] > expected_dim:
            state = state[:expected_dim]
        elif state.shape[0] < expected_dim:
            padded = np.zeros(expected_dim, dtype=state.dtype)
            padded[:state.shape[0]] = state
            state = padded
    except Exception:
        pass

    q_values = agent.get_q_values(state)
    best_action = int(np.argmax(q_values))

    action_names = ACTION_NAMES_DQN_ON_BUY if cfg.strategy_mode in {"dqn_on_buy", "dqn_on_buy_rr_box_sell"} else ACTION_NAMES
    action_ratios = ACTION_POSITION_RATIOS_DQN_ON_BUY if cfg.strategy_mode in {"dqn_on_buy", "dqn_on_buy_rr_box_sell"} else ACTION_POSITION_RATIOS

    target_ratio = action_ratios[best_action]
    trade_direction = "BUY" if target_ratio > 0 else "HOLD"

    # RRR Plan
    h4_entry = float(latest_row.get("h4_rr_entry_price", price))
    h4_sl = float(latest_row.get("h4_rr_stop_loss_price", np.nan))
    h4_tp = float(latest_row.get("h4_rr_take_profit_price", np.nan))
    h4_rrr = float(latest_row.get("h4_rr_ratio", 0.0) or 0.0)

    return {
        "ticker": cfg.ticker,
        "latest_close": price,
        "best_action": best_action,
        "best_action_name": action_names[best_action],
        "target_ratio": target_ratio,
        "trade_direction": trade_direction,
        "q_values": q_values,
        "action_names": action_names,
        "rr": {
            "entry": h4_entry,
            "stop_loss": h4_sl,
            "take_profit": h4_tp,
            "rrr": h4_rrr,
        },
        "mtf": {
            "w1_bias": float(latest_row.get("w1_smc_bias", 0)),
            "d1_bias": float(latest_row.get("d1_smc_bias", 0)),
            "h4_bias": float(latest_row.get("h4_smc_bias", 0)),
            "h1_bias": float(latest_row.get("h1_smc_bias", 0)),
            "confluence": float(latest_row.get("mtf_confluence_score", 0)),
        },
    }


def run_full_pipeline(cfg: Config, progress_bar=None, status_text=None) -> dict:
    """一次性完整執行所有後端流程。"""
    set_seed(cfg.seed)
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    if status_text:
        status_text.text("📡 正在下載並建構多時框資料...")
    mtf_df, df_h1_raw, df_d1_raw = download_and_build_mtf(cfg)

    if status_text:
        status_text.text("🔧 正在切割資料集與標準化...")
    train_df, val_df, test_df = split_data_time_order(mtf_df, cfg)
    feature_mean, feature_std = fit_standardizer(train_df, FEATURE_COLUMNS)
    train_df = apply_standardizer(train_df, FEATURE_COLUMNS, feature_mean, feature_std)
    val_df = apply_standardizer(val_df, FEATURE_COLUMNS, feature_mean, feature_std)
    test_df = apply_standardizer(test_df, FEATURE_COLUMNS, feature_mean, feature_std)

    # Check for cached model
    model_cache_path = cfg.outputs_dir / f"hw_model_{cfg.ticker.replace('.', '_')}_{cfg.strategy_mode}.pth"
    agent = None

    if model_cache_path.exists():
        if status_text:
            status_text.text(f"✅ 找到快取模型，直接載入：{model_cache_path.name}")
        test_env = make_env_v2(test_df, cfg)
        state_dim = test_env.reset().shape[0]
        action_dim = test_env.action_size
        agent = DQNAgent(state_dim, action_dim, cfg)
        ckpt = agent.load(str(model_cache_path))
        if ckpt and "feature_mean" in ckpt:
            feature_mean = pd.Series(ckpt["feature_mean"])
            feature_std = pd.Series(ckpt["feature_std"])
        if progress_bar:
            progress_bar.progress(1.0)
    else:
        if status_text:
            status_text.text(f"🏋️ 開始訓練 DQN（{cfg.episodes} episodes）...")
        agent, logs_df = train_agent(train_df, val_df, cfg, progress_bar, status_text)

        # Save model cache
        agent.save(
            str(model_cache_path),
            feature_columns=FEATURE_COLUMNS,
            feature_mean=feature_mean.to_dict(),
            feature_std=feature_std.to_dict(),
        )

    if status_text:
        status_text.text("📊 正在執行回測...")
    test_env = make_env_v2(test_df, cfg)
    bt = run_backtest(test_env, agent)

    if status_text:
        status_text.text("🤖 正在推論最新市場狀態...")
    rec = get_latest_recommendation(agent, mtf_df, cfg, feature_mean, feature_std)

    return {
        "mtf_df": mtf_df,
        "df_h1_raw": df_h1_raw,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "backtest": bt,
        "recommendation": rec,
    }


# ════════════════════════════════════════════════════════
# Chart Functions
# ════════════════════════════════════════════════════════

def build_kline_chart(df_h1_raw: pd.DataFrame, trades_df: pd.DataFrame, ticker: str) -> go.Figure:
    """建立 K 線圖 + 成交量 + BUY/SELL 標記。"""
    from utils.data_utils_v2 import ensure_datetime_index, reset_datetime_index
    df = ensure_datetime_index(df_h1_raw).tail(300).copy()  # 顯示最近 300 根 K 棒

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.02,
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="K 線",
        increasing_line_color="#10b981",
        decreasing_line_color="#ef4444",
        increasing_fillcolor="#10b981",
        decreasing_fillcolor="#ef4444",
        line_width=1,
    ), row=1, col=1)

    # Volume bars
    colors = ["#10b981" if c >= o else "#ef4444" for o, c in zip(df["open"], df["close"])]
    fig.add_trace(go.Bar(
        x=df.index,
        y=df["volume"],
        name="成交量",
        marker_color=colors,
        opacity=0.6,
        showlegend=False,
    ), row=2, col=1)

    # BUY / SELL markers from backtest trades
    if not trades_df.empty and "datetime" in trades_df.columns:
        trades_df = trades_df.copy()
        trades_df["datetime"] = pd.to_datetime(trades_df["datetime"])
        min_dt = df.index.min()
        max_dt = df.index.max()
        recent_trades = trades_df[
            (trades_df["datetime"] >= min_dt) &
            (trades_df["datetime"] <= max_dt)
        ]

        buys = recent_trades[recent_trades["type"] == "BUY"]
        sells = recent_trades[recent_trades["type"] == "SELL"]

        if not buys.empty:
            fig.add_trace(go.Scatter(
                x=buys["datetime"],
                y=buys["price"] * 0.995,
                mode="markers+text",
                name="BUY",
                marker=dict(symbol="triangle-up", size=14, color="#10b981", line=dict(color="#fff", width=1)),
                text=["B"] * len(buys),
                textposition="bottom center",
                textfont=dict(color="#10b981", size=10),
            ), row=1, col=1)

        if not sells.empty:
            fig.add_trace(go.Scatter(
                x=sells["datetime"],
                y=sells["price"] * 1.005,
                mode="markers+text",
                name="SELL",
                marker=dict(symbol="triangle-down", size=14, color="#ef4444", line=dict(color="#fff", width=1)),
                text=["S"] * len(sells),
                textposition="top center",
                textfont=dict(color="#ef4444", size=10),
            ), row=1, col=1)

    fig.update_layout(
        title=dict(text=f"<b>{ticker}</b> — H1 K 線走勢", font=dict(size=18, color="#e5e7eb"), x=0.0, xanchor="left"),
        paper_bgcolor="#0d1117",
        plot_bgcolor="#111827",
        font=dict(family="Inter", color="#9ca3af"),
        xaxis_rangeslider_visible=False,
        xaxis2=dict(showgrid=True, gridcolor="#1f2937"),
        yaxis=dict(showgrid=True, gridcolor="#1f2937", title="Price"),
        yaxis2=dict(showgrid=True, gridcolor="#1f2937", title="Volume"),
        legend=dict(bgcolor="rgba(17,24,39,0.8)", bordercolor="#374151", borderwidth=1),
        margin=dict(l=0, r=0, t=50, b=0),
        height=560,
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#1f2937", zeroline=False)
    return fig


def build_qvalue_chart(q_values: np.ndarray, action_names: dict) -> go.Figure:
    """建立 Q-values 橫向長條圖。"""
    labels = list(action_names.values())
    values = [float(q_values[i]) for i in range(len(labels))]
    best_idx = int(np.argmax(values))

    colors = ["#374151"] * len(labels)
    colors[best_idx] = "#60a5fa"

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color="#1f2937", width=1),
        ),
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        textfont=dict(color="#9ca3af", size=11),
    ))

    fig.update_layout(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#111827",
        font=dict(family="Inter", color="#9ca3af"),
        xaxis=dict(showgrid=True, gridcolor="#1f2937", title="Q-Value"),
        yaxis=dict(showgrid=False),
        margin=dict(l=0, r=60, t=10, b=10),
        height=160 + len(labels) * 30,
        showlegend=False,
    )
    return fig


def build_equity_chart(equity_df: pd.DataFrame, initial_cash: float) -> go.Figure:
    """建立資產曲線圖。"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity_df["datetime"],
        y=equity_df["portfolio_value"],
        mode="lines",
        name="Portfolio",
        line=dict(color="#60a5fa", width=2),
        fill="tozeroy",
        fillcolor="rgba(96,165,250,0.08)",
    ))
    fig.add_hline(y=initial_cash, line_dash="dash", line_color="#6b7280", line_width=1,
                  annotation_text="初始資金", annotation_font_color="#6b7280")
    fig.update_layout(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#111827",
        font=dict(family="Inter", color="#9ca3af"),
        xaxis=dict(showgrid=True, gridcolor="#1f2937"),
        yaxis=dict(showgrid=True, gridcolor="#1f2937", title="資產價值 ($)"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=260,
        showlegend=False,
        hovermode="x unified",
    )
    return fig


# ════════════════════════════════════════════════════════
# Sidebar
# ════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 📈 SMC & DQN\n**輕量化決策平台**")
    st.markdown("---")

    ticker = st.text_input("股票代號 (Ticker)", value="2330.TW", help="例：2330.TW（台積電）、AAPL（蘋果）")

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("開始日期", value=pd.to_datetime("2023-01-01"))
    with col2:
        end_date = st.date_input("結束日期", value=pd.to_datetime("2025-12-31"))

    st.markdown("**訓練設定**")
    episodes = st.slider("訓練 Episodes", min_value=5, max_value=100, value=30, step=5,
                         help="Episodes 越多訓練越充分，但耗時也越長。若有快取模型則自動跳過訓練。")

    strategy = st.selectbox(
        "策略模式",
        ["穩健型 (RRR ≥ 2.0)", "積極型 (RRR ≥ 1.5)"],
        help="穩健型：只在風報比 ≥ 2.0 時才進場；積極型：風報比 ≥ 1.5 即可進場。"
    )

    use_cache = st.toggle("使用模型快取", value=True, help="開啟後若已有訓練好的模型，直接載入跳過訓練。關閉則每次重新訓練。")

    st.markdown("---")
    run_btn = st.button("🚀 執行分析", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("""
    <div style='font-size: 11px; color: #4b5563; line-height: 1.6;'>
    <b>運作流程：</b><br>
    1. 下載 yfinance 股票資料<br>
    2. 計算 W1/D1/H4/H1 SMC 特徵<br>
    3. 訓練 Double DQN（或載入快取）<br>
    4. 回測測試集<br>
    5. 推論最新市場狀態<br>
    6. 渲染 K 線圖 + DQN 建議
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════
# Welcome Screen
# ════════════════════════════════════════════════════════

if not run_btn and "result" not in st.session_state:
    st.markdown("""
    <div style='text-align: center; padding: 80px 0;'>
        <div style='font-size: 64px; margin-bottom: 16px;'>📈</div>
        <h1 style='color: #e5e7eb; font-size: 36px; font-weight: 700; margin-bottom: 12px;'>
            SMC &amp; DQN 決策平台
        </h1>
        <p style='color: #6b7280; font-size: 16px; max-width: 480px; margin: 0 auto 32px;'>
            整合 Smart Money Concepts 市場結構分析與 Deep Q-Network 強化學習，<br>
            輸出股票走勢圖與 DQN 交易決策建議。
        </p>
        <div style='background: #1f2937; border-radius: 12px; padding: 20px 32px; display: inline-block; border: 1px solid #374151;'>
            <p style='color: #9ca3af; margin: 0; font-size: 14px;'>
                👈 在左側設定股票代號與參數，點擊 <strong style='color: #60a5fa;'>🚀 執行分析</strong> 開始
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ════════════════════════════════════════════════════════
# Execute Pipeline
# ════════════════════════════════════════════════════════

if run_btn:
    cfg = Config()
    cfg.ticker = ticker
    cfg.start_date = str(start_date)
    cfg.end_date = str(end_date)
    cfg.episodes = episodes
    cfg.strategy_mode = "dqn_on_buy_rr_box_sell"

    if "穩健" in strategy:
        cfg.training_rr_threshold = 2.0
        cfg.rr_target = 2.0
    else:
        cfg.training_rr_threshold = 1.5
        cfg.rr_target = 1.5

    # Clear cache if user toggled off
    if not use_cache:
        model_cache_path = cfg.outputs_dir / f"hw_model_{cfg.ticker.replace('.', '_')}_{cfg.strategy_mode}.pth"
        if model_cache_path.exists():
            model_cache_path.unlink()

    with st.container():
        progress_bar = st.progress(0, text="準備中...")
        status_text = st.empty()

        try:
            result = run_full_pipeline(cfg, progress_bar, status_text)
            st.session_state["result"] = result
            st.session_state["cfg"] = cfg
            progress_bar.progress(1.0, text="✅ 分析完成！")
            status_text.empty()
        except Exception as e:
            st.error(f"❌ 分析失敗：{e}")
            st.exception(e)
            st.stop()


# ════════════════════════════════════════════════════════
# Render Dashboard
# ════════════════════════════════════════════════════════

if "result" not in st.session_state:
    st.stop()

result = st.session_state["result"]
cfg = st.session_state["cfg"]
rec = result["recommendation"]
bt = result["backtest"]
metrics = bt["metrics"]

action = rec["trade_direction"]
action_color = "#10b981" if action == "BUY" else ("#ef4444" if action == "SELL" else "#6b7280")

# ── 1. Header ──
col_hero, col_ticker = st.columns([1, 2])

with col_hero:
    st.markdown(f"""
    <div class='action-hero' style='border-left-color: {action_color};'>
        <div class='action-label'>DQN 推薦動作</div>
        <div class='action-value' style='color: {action_color};'>{action}</div>
        <div style='color: #6b7280; font-size: 13px; margin-top: 8px;'>{rec["best_action_name"]}</div>
        <div style='color: #9ca3af; font-size: 12px; margin-top: 4px;'>最新收盤：<b style='color:#e5e7eb;'>{rec["latest_close"]:,.2f}</b></div>
    </div>
    """, unsafe_allow_html=True)

with col_ticker:
    # MTF Bias indicators
    mtf = rec["mtf"]
    def bias_html(label, value):
        color = "#10b981" if value > 0 else ("#ef4444" if value < 0 else "#6b7280")
        icon = "▲" if value > 0 else ("▼" if value < 0 else "—")
        return f"<span style='background:#1f2937;border-radius:6px;padding:4px 10px;margin:3px;display:inline-block;font-size:13px;color:{color};border:1px solid #374151;'>{icon} {label}: <b>{value:+.1f}</b></span>"

    confluence_color = "#10b981" if mtf["confluence"] > 2 else ("#ef4444" if mtf["confluence"] < -2 else "#f59e0b")
    st.markdown(f"""
    <div style='background:#111827;border-radius:12px;padding:20px 24px;border:1px solid #1f2937;height:100%;'>
        <div style='font-size:12px;color:#6b7280;margin-bottom:10px;'>📡 多時框 SMC 結構偏向</div>
        <div>
            {bias_html("W1", mtf["w1_bias"])}
            {bias_html("D1", mtf["d1_bias"])}
            {bias_html("H4", mtf["h4_bias"])}
            {bias_html("H1", mtf["h1_bias"])}
        </div>
        <div style='margin-top:12px;font-size:13px;color:#9ca3af;'>
            共振分數：<b style='color:{confluence_color};font-size:20px;'>{mtf["confluence"]:+.1f}</b>
            <span style='margin-left:12px;font-size:11px;color:#4b5563;'>
                （&gt;3 多方強烈 | &lt;-3 空方強烈）
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── 2. RRR Metrics ──
st.markdown("<div class='section-header'>🎯 交易計畫（基於 H4 結構）</div>", unsafe_allow_html=True)

rr = rec["rr"]
entry_v = rr.get("entry", np.nan)
sl_v = rr.get("stop_loss", np.nan)
tp_v = rr.get("take_profit", np.nan)
rrr_v = rr.get("rrr", 0.0)

def fmt(v, fmt_str="{:,.2f}"):
    return fmt_str.format(v) if pd.notna(v) and np.isfinite(v) else "N/A"

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>進場價位 (Entry)</div>
        <div class='metric-value blue'>{fmt(entry_v)}</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>停損 (Stop Loss)</div>
        <div class='metric-value red'>{fmt(sl_v)}</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>目標 (Take Profit)</div>
        <div class='metric-value green'>{fmt(tp_v)}</div>
    </div>""", unsafe_allow_html=True)
with c4:
    rrr_color = "green" if rrr_v >= cfg.training_rr_threshold else "yellow"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>風報比 (RRR)</div>
        <div class='metric-value {rrr_color}'>1 : {rrr_v:.2f}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── 3. K-line Chart ──
st.markdown("<div class='section-header'>📈 股票走勢圖（H1 K 線）</div>", unsafe_allow_html=True)
trades_df = bt["trades_df"]
kline_fig = build_kline_chart(result["df_h1_raw"], trades_df, cfg.ticker)
st.plotly_chart(kline_fig, use_container_width=True)

# ── 4. DQN Decision Panel ──
st.markdown("<div class='section-header'>🤖 DQN 決策面板</div>", unsafe_allow_html=True)

col_q, col_eq = st.columns([1, 2])
with col_q:
    st.caption("Q-Values（藍色 = 最佳動作）")
    q_fig = build_qvalue_chart(rec["q_values"], rec["action_names"])
    st.plotly_chart(q_fig, use_container_width=True)

with col_eq:
    st.caption("回測資產曲線（測試集期間）")
    if not bt["equity_df"].empty:
        eq_fig = build_equity_chart(bt["equity_df"], cfg.initial_cash)
        st.plotly_chart(eq_fig, use_container_width=True)
    else:
        st.info("回測資產曲線無資料。")

# ── 5. Backtest Summary ──
st.markdown("<div class='section-header'>📊 回測績效摘要</div>", unsafe_allow_html=True)

m1, m2, m3, m4, m5 = st.columns(5)
total_ret = metrics.get("total_return", 0) or 0
max_dd = metrics.get("max_drawdown", 0) or 0
sharpe = metrics.get("sharpe_ratio", 0) or 0
num_trades = metrics.get("num_trades", 0) or 0
win_rate = metrics.get("trade_win_rate", np.nan)

ret_color = "green" if total_ret > 0 else "red"
dd_color = "red" if max_dd > 0.1 else "yellow"
sharpe_color = "green" if sharpe > 1.0 else "yellow"

with m1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>總報酬</div>
        <div class='metric-value {ret_color}'>{total_ret*100:+.1f}%</div>
    </div>""", unsafe_allow_html=True)
with m2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>最大回撤</div>
        <div class='metric-value {dd_color}'>{max_dd*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)
with m3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Sharpe Ratio</div>
        <div class='metric-value {sharpe_color}'>{sharpe:.2f}</div>
    </div>""", unsafe_allow_html=True)
with m4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>交易次數</div>
        <div class='metric-value blue'>{num_trades}</div>
    </div>""", unsafe_allow_html=True)
with m5:
    win_str = f"{win_rate*100:.0f}%" if pd.notna(win_rate) else "N/A"
    wr_color = "green" if pd.notna(win_rate) and win_rate >= 0.5 else "yellow"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>交易勝率</div>
        <div class='metric-value {wr_color}'>{win_str}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── 6. Advanced Details (collapsible) ──
with st.expander("🔍 進階詳細資料", expanded=False):
    tab1, tab2, tab3 = st.tabs(["📋 完整回測指標", "📜 交易紀錄", "📈 回測動作序列"])

    with tab1:
        clean_metrics = {k: (f"{v*100:.2f}%" if "return" in k or "drawdown" in k or "rate" in k else
                             (f"{v:.4f}" if isinstance(v, float) else v))
                        for k, v in metrics.items()}
        st.json(clean_metrics)

    with tab2:
        if not trades_df.empty:
            display_cols = ["datetime", "type", "price", "value", "cost"]
            display_cols = [c for c in display_cols if c in trades_df.columns]
            st.dataframe(
                trades_df[display_cols].tail(50).style.applymap(
                    lambda v: "color: #10b981" if v == "BUY" else ("color: #ef4444" if v == "SELL" else ""),
                    subset=["type"]
                ),
                use_container_width=True,
                height=300,
            )
        else:
            st.info("無交易紀錄。")

    with tab3:
        if not bt["actions_df"].empty:
            st.dataframe(bt["actions_df"].tail(100), use_container_width=True, height=300)
        else:
            st.info("無動作紀錄。")

# Footer
st.markdown("""
<div style='text-align:center;color:#374151;font-size:11px;margin-top:40px;padding-top:16px;border-top:1px solid #1f2937;'>
    HW_Final — SMC & DQN 輕量化決策平台 | 僅供學術研究，不構成投資建議
</div>
""", unsafe_allow_html=True)
