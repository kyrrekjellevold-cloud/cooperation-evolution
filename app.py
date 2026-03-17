import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from collections import defaultdict
import random

st.set_page_config(
    page_title="Evolutionary Cooperation",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-header { font-size: 2.2rem; font-weight: 700; color: #1F497D; margin-bottom: 0; }
.sub-header  { font-size: 1rem; color: #666; margin-top: 4px; margin-bottom: 24px; }
.strat-card  {
    background: #f8f9fa; border-radius: 8px; padding: 12px 16px;
    margin: 5px 0; border-left: 5px solid;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAYOFF MATRIX  (standard Prisoner's Dilemma)
# T > R > P > S  and  2R > T + S
# ══════════════════════════════════════════════════════════════════════════════
T, R, P, S = 5, 3, 1, 0   # Temptation, Reward, Punishment, Sucker

def payoff(a: bool, b: bool):
    if a and b:     return R, R
    if a and not b: return S, T
    if not a and b: return T, S
    return P, P


# ══════════════════════════════════════════════════════════════════════════════
# STRATEGY FUNCTIONS
# Each function receives (my_history, opponent_history) and returns bool
# ══════════════════════════════════════════════════════════════════════════════
def fn_tft(my, opp):     return opp[-1] if opp else True
def fn_tf2t(my, opp):    return True if len(opp) < 2 else not (not opp[-1] and not opp[-2])
def fn_gtft(my, opp):    return True if not opp or opp[-1] else random.random() < 0.1
def fn_coop(my, opp):    return True
def fn_defect(my, opp):  return False
def fn_rand(my, opp):    return random.random() < 0.5
def fn_grudge(my, opp):  return all(opp)
def fn_pavlov(my, opp):
    if not my: return True
    return payoff(my[-1], opp[-1])[0] in (R, T)

STRATEGIES = {
    "Tit for Tat": {
        "fn": fn_tft, "first": True, "color": "#1565C0",
        "desc": "Cooperates first, then copies the opponent's last move. "
                "Simple, forgiving, and retaliatory.",
    },
    "Tit for Two Tats": {
        "fn": fn_tf2t, "first": True, "color": "#0097A7",
        "desc": "Only defects after two consecutive defections from the opponent. "
                "More forgiving than classic TfT.",
    },
    "Generous TfT": {
        "fn": fn_gtft, "first": True, "color": "#2E7D32",
        "desc": "Like TfT but randomly forgives a defection (10% chance). "
                "Avoids retaliatory death spirals.",
    },
    "Grudger": {
        "fn": fn_grudge, "first": True, "color": "#E65100",
        "desc": "Cooperates until the opponent defects once — "
                "then defects forever. Unforgiving.",
    },
    "Pavlov": {
        "fn": fn_pavlov, "first": True, "color": "#6A1B9A",
        "desc": "Win-stay, lose-shift: repeats the last move if it scored well, "
                "switches if it didn't.",
    },
    "Always Cooperate": {
        "fn": fn_coop, "first": True, "color": "#558B2F",
        "desc": "Always cooperates unconditionally. "
                "Exploited by defectors, but maximises mutual gain.",
    },
    "Always Defect": {
        "fn": fn_defect, "first": False, "color": "#C62828",
        "desc": "Always defects unconditionally. "
                "Cannot be exploited, but achieves only mutual punishment.",
    },
    "Random": {
        "fn": fn_rand, "first": None, "color": "#757575",
        "desc": "Cooperates or defects at random (50 / 50) each round.",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# GAME ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def play_match(name_a: str, name_b: str, rounds: int, seed: int = 42):
    """Play a full match; returns (score_a, score_b, hist_a, hist_b)."""
    random.seed(seed)
    sa, sb = STRATEGIES[name_a], STRATEGIES[name_b]
    ha, hb = [], []
    score_a = score_b = 0
    for r in range(rounds):
        if r == 0:
            ma = sa["first"] if sa["first"] is not None else random.random() < 0.5
            mb = sb["first"] if sb["first"] is not None else random.random() < 0.5
        else:
            ma = sa["fn"](ha, hb)
            mb = sb["fn"](hb, ha)
        pa, pb = payoff(ma, mb)
        score_a += pa
        score_b += pb
        ha.append(ma)
        hb.append(mb)
    return score_a, score_b, ha, hb


@st.cache_data
def compute_score_matrix(strategy_names: tuple, rounds: int) -> np.ndarray:
    """Average score per round for every strategy pair (cached, deterministic)."""
    n = len(strategy_names)
    matrix = np.zeros((n, n))
    for i, a in enumerate(strategy_names):
        for j, b in enumerate(strategy_names):
            sa, _, _, _ = play_match(a, b, rounds, seed=42)
            matrix[i][j] = sa / rounds
    return matrix


@st.cache_data
def cached_tournament(strategy_names: tuple, rounds: int):
    scores   = defaultdict(float)
    coop_acc = defaultdict(list)
    heat     = {a: {b: 0 for b in strategy_names} for a in strategy_names}
    for i, a in enumerate(strategy_names):
        for j, b in enumerate(strategy_names):
            sa, sb, ha, hb = play_match(a, b, rounds, seed=42)
            heat[a][b] = sa
            if a != b:
                scores[a]    += sa
                scores[b]    += sb
                coop_acc[a].append(np.mean(ha))
                coop_acc[b].append(np.mean(hb))
    avg_coop = {k: float(np.mean(v)) if v else 0.0 for k, v in coop_acc.items()}
    return dict(scores), avg_coop, heat


@st.cache_data
def run_replicator(
    strategy_names: tuple,
    init_tuple: tuple,
    rounds: int,
    generations: int,
    mutation: float,
) -> np.ndarray:
    """
    Replicator dynamics with mutation.
    Returns array of shape (generations+1, n_strategies).
    """
    matrix = compute_score_matrix(strategy_names, rounds)
    freqs  = np.array(init_tuple, dtype=float)
    freqs /= freqs.sum()
    n      = len(strategy_names)
    hist   = [freqs.copy()]

    for _ in range(generations):
        fitness     = matrix @ freqs
        avg_fitness = freqs @ fitness
        if avg_fitness < 1e-10:
            break
        freqs  = freqs * fitness / avg_fitness
        freqs  = (1 - mutation) * freqs + (mutation / n)
        freqs  = np.clip(freqs, 0, 1)
        freqs /= freqs.sum()
        hist.append(freqs.copy())

    return np.array(hist)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown("### Strategies")
    selected = [
        name for name in STRATEGIES
        if st.checkbox(name, value=True, help=STRATEGIES[name]["desc"])
    ]
    if len(selected) < 2:
        st.error("Select at least 2 strategies.")
        st.stop()

    st.markdown("### Match")
    rounds = st.slider("Rounds per match", 10, 500, 100, 10)

    st.markdown("### Evolution")
    generations = st.slider("Generations", 10, 500, 150, 10)
    mutation    = st.slider(
        "Mutation rate", 0.000, 0.050, 0.005, 0.001, format="%.3f",
        help="Probability each unit randomly switches strategy each generation.",
    )

    st.markdown("### Payoff Matrix")
    st.markdown(f"""
| | 🤝 C | 💀 D |
|---|:---:|:---:|
| **🤝 C** | {R}, {R} | {S}, {T} |
| **💀 D** | {T}, {S} | {P}, {P} |

T={T} &nbsp; R={R} &nbsp; P={P} &nbsp; S={S}
""")


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="main-header">🤝 Evolutionary Cooperation</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">How does cooperation emerge when selfishness seems to pay? '
    'Explore the Iterated Prisoner\'s Dilemma.</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(["🏆 Tournament", "🧬 Evolution", "⚔️ Head-to-Head", "📖 About"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — TOURNAMENT
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Round-Robin Tournament")
    st.markdown(
        "Every strategy plays every other strategy for **{} rounds**. "
        "Highest total score wins.".format(rounds)
    )

    scores, avg_coop, heat_data = cached_tournament(tuple(selected), rounds)

    sorted_names = sorted(scores, key=lambda n: -scores[n])
    sorted_vals  = [scores[n] for n in sorted_names]
    sorted_coops = [avg_coop.get(n, 0) * 100 for n in sorted_names]
    colors       = [STRATEGIES[n]["color"] for n in sorted_names]

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure(go.Bar(
            x=sorted_vals, y=sorted_names, orientation="h",
            marker_color=colors,
            text=[f"{v:,.0f}" for v in sorted_vals], textposition="outside",
        ))
        fig.update_layout(
            title="Total Score (all matches)", xaxis_title="Score",
            yaxis=dict(autorange="reversed"),
            height=380, margin=dict(l=0, r=80, t=40, b=0),
            plot_bgcolor="white",
        )
        fig.update_xaxes(showgrid=True, gridcolor="#eee")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = go.Figure(go.Bar(
            x=sorted_coops, y=sorted_names, orientation="h",
            marker_color=colors,
            text=[f"{v:.0f}%" for v in sorted_coops], textposition="outside",
        ))
        fig2.update_layout(
            title="Average Cooperation Rate", xaxis_title="Cooperation (%)",
            xaxis_range=[0, 115],
            yaxis=dict(autorange="reversed"),
            height=380, margin=dict(l=0, r=80, t=40, b=0),
            plot_bgcolor="white",
        )
        fig2.update_xaxes(showgrid=True, gridcolor="#eee")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Score Matrix")
    st.caption("Each cell shows the row strategy's score when playing the column strategy.")

    df_heat = pd.DataFrame(
        {a: {b: heat_data[a][b] for b in selected} for a in selected}
    ).T

    fig3 = go.Figure(go.Heatmap(
        z=df_heat.values,
        x=df_heat.columns.tolist(),
        y=df_heat.index.tolist(),
        colorscale="RdYlGn",
        text=df_heat.values, texttemplate="%{text}",
        showscale=True,
    ))
    fig3.update_layout(
        height=max(320, len(selected) * 52 + 80),
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(title="Opponent →", side="top"),
        yaxis=dict(title="Strategy →"),
    )
    st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EVOLUTION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Evolutionary Simulation")
    st.markdown(
        "Strategies compete in a shared population. Each generation, strategies with higher "
        "average scores **reproduce more**. Uses **replicator dynamics** with optional mutation."
    )

    st.markdown("**Starting population (relative shares):**")
    init_cols = st.columns(len(selected))
    init_vals = []
    for i, name in enumerate(selected):
        with init_cols[i]:
            v = st.number_input(
                name, min_value=0, max_value=100,
                value=100 // len(selected), step=5, key=f"evo_{name}",
            )
            init_vals.append(v)

    if sum(init_vals) == 0:
        st.warning("At least one strategy must have a share > 0.")
        st.stop()

    history = run_replicator(
        tuple(selected), tuple(init_vals), rounds, generations, mutation
    )

    # Stacked area chart
    fig_evo = go.Figure()
    gen_x = list(range(len(history)))
    for i, name in enumerate(selected):
        fig_evo.add_trace(go.Scatter(
            x=gen_x, y=history[:, i] * 100,
            name=name, mode="lines",
            line=dict(width=0.5, color=STRATEGIES[name]["color"]),
            stackgroup="one",
            fillcolor=STRATEGIES[name]["color"],
            hovertemplate=f"<b>{name}</b>: %{{y:.1f}}%<extra></extra>",
        ))
    fig_evo.update_layout(
        title="Population Composition Over Generations",
        xaxis_title="Generation", yaxis_title="Population Share (%)",
        yaxis=dict(range=[0, 100]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=460, hovermode="x unified", plot_bgcolor="white",
    )
    fig_evo.update_xaxes(showgrid=True, gridcolor="#eee")
    fig_evo.update_yaxes(showgrid=True, gridcolor="#eee")
    st.plotly_chart(fig_evo, use_container_width=True)

    # Individual trajectory lines
    fig_lines = go.Figure()
    for i, name in enumerate(selected):
        fig_lines.add_trace(go.Scatter(
            x=gen_x, y=history[:, i] * 100,
            name=name, mode="lines",
            line=dict(width=2, color=STRATEGIES[name]["color"]),
            hovertemplate=f"<b>{name}</b>: %{{y:.1f}}%<extra></extra>",
        ))
    fig_lines.update_layout(
        title="Individual Strategy Trajectories",
        xaxis_title="Generation", yaxis_title="Population Share (%)",
        height=360, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white",
    )
    fig_lines.update_xaxes(showgrid=True, gridcolor="#eee")
    fig_lines.update_yaxes(showgrid=True, gridcolor="#eee")
    st.plotly_chart(fig_lines, use_container_width=True)

    # Summary
    st.subheader("Final State")
    final       = history[-1]
    winner_idx  = int(np.argmax(final))
    winner_name = selected[winner_idx]

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("🏆 Dominant strategy", winner_name, f"{final[winner_idx]*100:.1f}% of population")
    mc2.metric("Generations run", len(history) - 1)
    mc3.metric("Mutation rate", f"{mutation:.3f}")

    st.info(f"**{winner_name}:** {STRATEGIES[winner_name]['desc']}")

    final_df = pd.DataFrame({
        "Strategy": selected,
        "Final share": [f"{v * 100:.2f}%" for v in final],
    }).sort_values("Final share", ascending=False)
    st.dataframe(final_df, hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — HEAD-TO-HEAD
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Head-to-Head Match")

    hh_col1, hh_col2 = st.columns(2)
    with hh_col1:
        p1 = st.selectbox("Player 1", selected, index=0, key="hh_p1")
    with hh_col2:
        p2 = st.selectbox("Player 2", selected, index=min(1, len(selected) - 1), key="hh_p2")

    sa, sb, ha, hb = play_match(p1, p2, rounds, seed=42)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"🔵 {p1}", sa, f"{sa / rounds:.2f} / round")
    m2.metric(f"🔴 {p2}", sb, f"{sb / rounds:.2f} / round")
    m3.metric("🤝 Both cooperate", f"{sum(a and b for a, b in zip(ha, hb))} rounds")
    m4.metric("💥 Both defect",    f"{sum(not a and not b for a, b in zip(ha, hb))} rounds")

    # Move grid (show up to 150 rounds)
    st.subheader("Move History")
    st.caption("🟦 Cooperate &nbsp;&nbsp; 🟥 Defect")
    SHOW = min(rounds, 150)

    def move_grid(hist, label):
        cells = "".join(
            f'<span title="Round {i+1}" style="display:inline-block;width:12px;height:12px;'
            f'margin:1px;border-radius:2px;background:{"#1565C0" if m else "#C62828"};"></span>'
            for i, m in enumerate(hist[:SHOW])
        )
        return (
            f'<div style="font-size:13px;font-weight:600;color:#444;margin-bottom:3px;">{label}</div>'
            f'<div style="line-height:1.6;">{cells}</div>'
        )

    st.markdown(move_grid(ha, p1), unsafe_allow_html=True)
    st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)
    st.markdown(move_grid(hb, p2), unsafe_allow_html=True)
    if rounds > SHOW:
        st.caption(f"Showing first {SHOW} of {rounds} rounds.")

    # Cumulative scores
    round_scores_a = [payoff(ma, mb)[0] for ma, mb in zip(ha, hb)]
    round_scores_b = [payoff(ma, mb)[1] for ma, mb in zip(ha, hb)]
    cum_a = np.cumsum(round_scores_a)
    cum_b = np.cumsum(round_scores_b)
    x     = list(range(1, rounds + 1))

    fig_cum = go.Figure()
    for player, cum, name in [(p1, cum_a, p1), (p2, cum_b, p2)]:
        c = STRATEGIES[name]["color"]
        fig_cum.add_trace(go.Scatter(
            x=x, y=cum, name=player,
            line=dict(color=c, width=2),
            fill="tozeroy", fillcolor=c + "22",
            hovertemplate=f"Round %{{x}}<br>Score: %{{y}}<extra>{player}</extra>",
        ))
    fig_cum.update_layout(
        title="Cumulative Score", xaxis_title="Round", yaxis_title="Score",
        height=320, hovermode="x unified", plot_bgcolor="white",
        legend=dict(orientation="h"),
    )
    fig_cum.update_xaxes(showgrid=True, gridcolor="#eee")
    fig_cum.update_yaxes(showgrid=True, gridcolor="#eee")
    st.plotly_chart(fig_cum, use_container_width=True)

    # Per-round score
    fig_per = go.Figure()
    for player, rscores, name in [(p1, round_scores_a, p1), (p2, round_scores_b, p2)]:
        c = STRATEGIES[name]["color"]
        fig_per.add_trace(go.Bar(
            x=x, y=rscores, name=player,
            marker_color=c + "99",
            hovertemplate=f"Round %{{x}}<br>Score: %{{y}}<extra>{player}</extra>",
        ))
    fig_per.update_layout(
        title="Score per Round", xaxis_title="Round", yaxis_title="Score",
        barmode="overlay", height=280, hovermode="x unified",
        plot_bgcolor="white", legend=dict(orientation="h"),
    )
    st.plotly_chart(fig_per, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("About this app")

    st.markdown(f"""
## The Prisoner's Dilemma

Two players each choose to **cooperate** or **defect** — simultaneously, without knowing what
the other will do. The payoffs create a fundamental tension: defecting is individually rational,
but mutual cooperation produces the best collective outcome.

| | 🤝 Cooperate | 💀 Defect |
|---|---|---|
| **🤝 Cooperate** | Both get **R = {R}** | Sucker gets **S = {S}**, defector gets **T = {T}** |
| **💀 Defect** | Defector gets **T = {T}**, sucker gets **S = {S}** | Both get **P = {P}** |

The **iterated** version — played repeatedly between the same players — changes everything.
Players can build reputations, retaliate, forgive, and develop history-based strategies.

## Why Tit for Tat Wins

Robert Axelrod's famous 1980 computer tournaments showed that **Tit for Tat** consistently
outperformed all other strategies. Its four properties explain why:

- **Nice** — never defects first
- **Retaliatory** — immediately punishes defection
- **Forgiving** — returns to cooperation as soon as the opponent does
- **Clear** — simple enough for opponents to understand and adapt to

## Evolutionary Dynamics

This app uses **replicator dynamics** — a model from evolutionary game theory where each
strategy's growth rate is proportional to how its fitness compares to the population average:

> *f_i(t+1) = f_i(t) × fitness_i / avg_fitness*

With **mutation**, a small probability each generation prevents any strategy from going
completely extinct — allowing the system to explore and recover.

## Strategies
""")

    for name, info in STRATEGIES.items():
        st.markdown(
            f'<div class="strat-card" style="border-left-color:{info["color"]}">'
            f'<b>{name}</b><br>'
            f'<span style="color:#555;font-size:0.9rem">{info["desc"]}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("""
---
Built with [Streamlit](https://streamlit.io) ·
Inspired by Robert Axelrod's *[The Evolution of Cooperation](https://en.wikipedia.org/wiki/The_Evolution_of_Cooperation)* (1984)
""")
