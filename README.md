# 🗺️ Estaduais 2027 — Bayesian Prediction Model

[![Update predictions](https://github.com/davescordova/estaduais/actions/workflows/update.yml/badge.svg)](https://github.com/davescordova/estaduais/actions/workflows/update.yml)
[![Live page](https://img.shields.io/badge/live-GitHub%20Pages-2ea44f?logo=github)](https://davescordova.github.io/estaduais/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyMC](https://img.shields.io/badge/PyMC-Bayesian-1F77B4)](https://www.pymc.io/)
[![JAX](https://img.shields.io/badge/JAX%20%2B%20NumPyro-NUTS-A8B1FF)](https://num.pyro.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Daily-updated probabilities for **26 Brazilian state championships in 2027**: title, final, semifinal, knockout and relegation for every club.

👉 **[Open the interactive map](https://davescordova.github.io/estaduais/)**. Click a state, or pick it from the list. São Paulo opens the Paulistão page.

🔗 Sister projects: **[Brasileirão 2027](https://github.com/davescordova/brasileirao)** and **[Paulistão 2027](https://github.com/davescordova/paulistao)**, same model.

---

## 📊 What it shows

For the state you pick:

| Column | Meaning |
|---|---|
| 🧮 Expected points | average first-phase points over the simulations |
| 🎟️ Knockout | reaches the knockout stage |
| 🟡 Semifinal | reaches the semifinal (hidden when it is the first knockout round) |
| 🥈 Final | reaches the final |
| 🏆 Title | wins the championship |
| 🔻 Relegation | finishes in the relegation places of the first phase |

Above the table: the favourite, the 2026 backtest result for that state and the weight given to past seasons (`shrink`). The page link keeps the state, e.g. [`#mt`](https://davescordova.github.io/estaduais/#mt). A CSV with every probability can be downloaded from the page.

## 🧠 How it works

1. **Which clubs play in 2027**: the script checks the clubs against the results table every day.
   - If `data/fixtures/<state>_2027.csv` exists, its clubs and fixture are used. Missing scores are filled in from ESPN (day by day: it answers 400 to a date range) and, as fallback, from the [placar.com.br](https://placar.com.br/tabelas/) table of the state, and written back to the file, so results build up day after day.
   - The 2027 first-phase fixtures of 25 states were taken from [ogol](https://www.ogol.com.br/futebol/estaduais) on 1 January 2027 (Paraibano: only round 1 published).
   - Otherwise, when ESPN or placar.com.br lists the whole first phase, it becomes the fixture.
   - Otherwise the club list confirmed by the state federation (`teams_2027` in [`data/states.json`](data/states.json)) is used.
   - Without it, the 2026 clubs minus the relegated ones, plus placeholders for the promoted clubs (`Promovido 1`, `Promovido 2`).
   
   The log lists the clubs that came in and went out, and any ESPN or placar name it could not match to a past club (fix it in `ALIASES`).
2. **Chained prior**: team strengths do not start from zero. The 2020–2026 editions (9,917 matches from Soccerway) were fitted in order, and each edition's posterior became the next edition's prior, multiplied by `shrink`. The strengths of every edition are saved in [`data/banks/`](data/banks), so the 2027 prior is rebuilt for whichever clubs the check above finds:
   - clubs that stayed keep `shrink` × last edition's strength;
   - clubs back after some years reuse their old strength, weighted by `shrink ** editions away`, completed with the newcomer value;
   - clubs new to the period get the newcomer value: the average of the one-and-done clubs of the period, completed with last edition's weakest clubs when there are fewer than three.
3. **Model**: Bayesian Poisson model with an attack and a defense strength per club plus a home-advantage term, fitted with NUTS (PyMC + NumPyro) on the 2027 matches played so far.
4. **Simulation**: 20,000 Monte Carlo simulations of the first phase and the knockout of each state, in the 2027 format ([`formats.py`](formats.py)): the 2026 edition, updated from the federations where the regulation changed (Mineiro, Cearense, Pernambucano, Maranhense, Paraibano, Catarinense). Played first-phase results are kept. Better-placed club hosts the single match or the second leg; knockout draws go to penalties, 50/50.
5. **Output**: `site/estaduais.json`, the page, `site/probabilities.csv` and a dated snapshot in [`data/history/`](data/history).

## 🧪 Backtest

Walk-forward test, week by week: each week predicted only with the matches played before it. `shrink` was tuned on 2025 (chain 2020–2024, grid 0.3 / 0.5 / 0.7 / 0.9) and then tested on 2026 (chain 2020–2025). Lower log-loss is better; guessing 1/3 for each result gives 1.099.

The chained prior beat the current-edition-only model in **25 of 26** states in 2026.

| State | Championship | Shrink | Log-loss 2026, chained | Log-loss 2026, current edition only | ESPN table tried |
|---|---|---|---|---|---|
| AC | Acreano | 0.3 | **1.038** | 1.050 | — |
| AL | Alagoano | 0.9 | **0.908** | 1.123 | — |
| AP | Amapaense | 0.9 | **1.091** | 1.100 | — |
| AM | Amazonense | 0.9 | **0.985** | 1.036 | — |
| BA | Baiano | 0.9 | **1.000** | 1.152 | `bra.camp.baiano` |
| CE | Cearense | 0.9 | **0.939** | 0.957 | `bra.camp.cearense` |
| DF | Brasiliense | 0.9 | **0.893** | 0.920 | — |
| ES | Capixaba | 0.5 | **1.116** | 1.190 | — |
| GO | Goiano | 0.5 | **1.012** | 1.015 | `bra.camp.goiano` |
| MA | Maranhense | 0.9 | **1.052** | 1.136 | — |
| MT | Mato-Grossense | 0.7 | **1.153** | 1.321 | — |
| MS | Sul-Mato-Grossense | 0.9 | **1.118** | 1.137 | — |
| MG | Mineiro | 0.9 | **1.128** | 1.255 | `bra.camp.mineiro` |
| PR | Paranaense | 0.9 | **1.058** | 1.137 | `bra.camp.paranaense` |
| PB | Paraibano | 0.9 | **1.091** | 1.221 | — |
| PA | Paraense | 0.9 | **1.057** | 1.259 | — |
| PE | Pernambucano | 0.5 | **0.969** | 1.102 | `bra.camp.pernambucano` |
| PI | Piauiense | 0.3 | **1.058** | 1.101 | — |
| RN | Potiguar | 0.9 | **0.937** | 1.028 | — |
| RS | Gaúcho | 0.9 | **1.016** | 1.149 | `bra.camp.gaucho` |
| RJ | Carioca | 0.5 | **1.053** | 1.145 | `bra.camp.carioca` |
| RO | Rondoniense | 0.9 | 0.970 | **0.903** | — |
| RR | Roraimense | 0.7 | **0.762** | 0.868 | — |
| SC | Catarinense | 0.3 | **1.050** | 1.145 | `bra.camp.catarinense` |
| SE | Sergipano | 0.9 | **1.008** | 1.067 | — |
| TO | Tocantinense | 0.9 | **0.969** | 1.165 | — |

## 🤖 Automation

A [GitHub Actions workflow](.github/workflows/update.yml) runs every day at **03:17 (Brasília)**:

- runs `estaduais.py`
- commits a dated snapshot to [`data/history/`](data/history)
- publishes `site/` to GitHub Pages

It can also be started by hand from the Actions tab (**Run workflow**).

## ✍️ Adding a fixture

When a federation publishes the 2027 table, save it as `data/fixtures/<state>_2027.csv`:

```csv
round,date,home_team,away_team,home_goals,away_goals
1,2027-01-17,Cuiaba,Mixto,,
```

Club names follow `data/banks/<state>.json` (Soccerway spelling). A new club can use any name and gets the newcomer value. Leave the scores empty: they are filled in from ESPN or placar.com.br, or can be typed by hand.

## 💻 Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python estaduais.py
```

Then open `site/index.html` through a local server (`python -m http.server -d site`). `ESTADUAIS_ONLY=mineiro,carioca` runs only some states, and `ESTADUAIS_OFFLINE=1` skips ESPN and placar.com.br.

## 📁 Structure

```
├── estaduais.py            # clubs check → prior → model → simulation → page data
├── estaduais_lib.py        # model, chained prior and simulation building blocks
├── formats.py              # 2027 format of each championship
├── web/index.html          # the page (map + table)
├── requirements.txt
├── data/states.json        # shrink, relegation places, 2027 clubs and groups, ESPN and placar tables, backtest
├── data/banks/             # strengths of every edition 2020–2026, per state
├── data/brazil_map.json    # state outlines for the map
├── data/fixtures/          # 2027 first-phase fixtures, with the scores found so far
├── data/history/           # daily CSV snapshots
└── .github/workflows/update.yml
```

## ⚠️ Limitations

- Formats are those of 2026, read from Soccerway, updated in December 2026 from the federations; a few were simplified (Amazonense) and where the fixture is not known (Paraibano) opponents are drawn at random.
- Knockout results are simulated, not read: once the knockout starts, the probabilities still update with the strengths, but a tie already decided is not fixed.
- ESPN covers 9 state championships and its endpoint is unofficial; placar.com.br covers 24 (not the Paraibano, and the Gaúcho page still showed 2026 on 1 January 2027). The log of each run says which ones answered.
- The probabilities are model estimates, not certainties.

## 📄 License

[MIT](LICENSE) © 2026 Daves de Azevedo Cordova
