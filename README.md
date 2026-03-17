# 🤝 Evolutionary Cooperation

An interactive Streamlit app that explores how cooperation emerges through the **Iterated Prisoner's Dilemma** — inspired by Robert Axelrod's landmark 1984 work *The Evolution of Cooperation*.

## Features

| Tab | What it shows |
|---|---|
| 🏆 **Tournament** | Round-robin: every strategy vs every other. Score ranking + cooperation rates + heatmap |
| 🧬 **Evolution** | Replicator dynamics: watch strategies rise and fall over generations |
| ⚔️ **Head-to-Head** | Two strategies play each other — move grid + cumulative scores |
| 📖 **About** | Explanation of the Prisoner's Dilemma, TfT, and replicator dynamics |

## Strategies included

- **Tit for Tat** — cooperate first, mirror last move
- **Tit for Two Tats** — only defect after two consecutive defections
- **Generous TfT** — like TfT but occasionally forgives (10%)
- **Grudger** — cooperates until first betrayal, then defects forever
- **Pavlov** — win-stay, lose-shift
- **Always Cooperate** — unconditional cooperation
- **Always Defect** — unconditional defection
- **Random** — 50/50 each round

## Run locally

```bash
git clone https://github.com/YOUR_USERNAME/evolutionary-cooperation
cd evolutionary-cooperation
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud (free)

1. Push this repo to GitHub (public repository)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Select your repository, branch `main`, and set **Main file path** to `app.py`
5. Click **Deploy** — live in ~60 seconds

## How the simulation works

The evolution tab uses **replicator dynamics** — a standard model from evolutionary game theory:

```
f_i(t+1) = f_i(t) × fitness_i / avg_fitness
```

Where `fitness_i` is strategy i's average score against the current population mix.
A **mutation rate** parameter prevents extinction and lets the system explore.

---

Inspired by: Axelrod, R. (1984). *The Evolution of Cooperation*. Basic Books.
