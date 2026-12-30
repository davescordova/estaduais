"""Shared model code for the state championship notebooks (Estaduais).

Bayesian Poisson model (attack/defense per team + home advantage) with a chained
prior across editions, walk-forward backtest by week, and simulation building
blocks (league tables, knockout ties) that each state's notebook combines into
its own tournament format.
"""

import gc
import json
import os

import jax
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pymc as pm
import pymc.sampling.jax
import pytensor.tensor as pt
from scipy.stats import poisson

DRAWS = 1000
TUNE = 1000
CHAINS = 4
MAX_GOALS = 15
RETURNING_SD = 0.25
PROMOTED_SD = 0.35
FIRST_SEASON_SD = 1.0
BASELINE_SD = 2.0
MIN_NEWCOMER_REFERENCE = 3


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_history(path):
    raw = pd.read_csv(path, parse_dates=["date"])
    raw = raw.rename(columns={"home_goals": "home_score", "away_goals": "away_score"})
    raw["block"] = raw["date"].dt.strftime("%G-W%V")
    return {s: df.sort_values("date").reset_index(drop=True) for s, df in raw.groupby("season")}


def season_teams(df):
    return sorted(pd.unique(df[["home_team", "away_team"]].values.ravel()))


def league_teams(df):
    """Clubs of the top level in an edition (league-stage matches of the main sections)."""
    league = df[df["stage"] == "league"]
    second = league["section"].str.contains("Segundo nível|Despromoção|Despromocao", regex=True)
    first = league[~second] if (~second).any() else league
    return season_teams(first) if len(first) else season_teams(df)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def flat_prior(teams, sd):
    n = len(teams)
    return {"teams": list(teams), "source": ["flat"] * n,
            "att_mu": np.zeros(n), "att_sd": np.full(n, sd),
            "def_mu": np.zeros(n), "def_sd": np.full(n, sd),
            "home_mu": 0.0, "home_sd": 1.0, "int_mu": 0.0, "int_sd": 2.0}


def draws_from_prior(prior, n_draws, seed=0):
    rng = np.random.default_rng(seed)
    n = len(prior["teams"])
    att = rng.normal(prior["att_mu"], prior["att_sd"], size=(n_draws, n))
    dfn = rng.normal(prior["def_mu"], prior["def_sd"], size=(n_draws, n))
    return {"att": att - att.mean(axis=1, keepdims=True), "def": dfn - dfn.mean(axis=1, keepdims=True),
            "home": rng.normal(prior["home_mu"], prior["home_sd"], size=n_draws),
            "intercept": rng.normal(prior["int_mu"], prior["int_sd"], size=n_draws)}


def fit_model(matches, prior, seed=42):
    if len(matches) == 0:
        return draws_from_prior(prior, DRAWS * CHAINS, seed)
    team_to_idx = {t: i for i, t in enumerate(prior["teams"])}
    matches = matches[matches["home_team"].isin(team_to_idx) & matches["away_team"].isin(team_to_idx)]
    home_idx = matches["home_team"].map(team_to_idx).values
    away_idx = matches["away_team"].map(team_to_idx).values
    n = len(prior["teams"])
    with pm.Model():
        att_offset = pm.ZeroSumNormal("att_offset", sigma=1.0, shape=n)
        def_offset = pm.ZeroSumNormal("def_offset", sigma=1.0, shape=n)
        atts_raw = prior["att_mu"] + prior["att_sd"] * att_offset
        defs_raw = prior["def_mu"] + prior["def_sd"] * def_offset
        atts = pm.Deterministic("atts", atts_raw - atts_raw.mean())
        defs = pm.Deterministic("defs", defs_raw - defs_raw.mean())
        home_adv = pm.Normal("home_adv", mu=prior["home_mu"], sigma=prior["home_sd"])
        intercept = pm.Normal("intercept", mu=prior["int_mu"], sigma=prior["int_sd"])
        home_theta = pt.exp(intercept + home_adv + atts[home_idx] - defs[away_idx])
        away_theta = pt.exp(intercept + atts[away_idx] - defs[home_idx])
        pm.Poisson("home_goals", mu=home_theta, observed=matches["home_score"].values)
        pm.Poisson("away_goals", mu=away_theta, observed=matches["away_score"].values)
        idata = pymc.sampling.jax.sample_numpyro_nuts(
            draws=DRAWS, tune=TUNE, chains=CHAINS, chain_method="vectorized", progressbar=False,
            random_seed=seed, postprocessing_backend="cpu", compute_convergence_checks=False)
    post = idata.posterior
    draws = {"att": np.asarray(post["atts"].values.reshape(-1, n)),
             "def": np.asarray(post["defs"].values.reshape(-1, n)),
             "home": np.asarray(post["home_adv"].values.reshape(-1)),
             "intercept": np.asarray(post["intercept"].values.reshape(-1))}
    del idata, post
    gc.collect()
    jax.clear_caches()
    return draws


# --------------------------------------------------------------------------
# Chained prior (same rule as the Brasileirão and the Paulistão)
# --------------------------------------------------------------------------
def season_strengths(draws, teams):
    return {t: (float(draws["att"][:, i].mean()), float(draws["def"][:, i].mean())) for i, t in enumerate(teams)}


def newcomer_base(strengths, elite, last_season, new_teams):
    """One-and-done top-level clubs of the period, completed with last season's
    relegated clubs and then with its weakest clubs while there are fewer than
    MIN_NEWCOMER_REFERENCE."""
    appearances = {}
    for s in sorted(elite):
        for t in elite[s]:
            appearances.setdefault(t, []).append(s)
    reference = {t: strengths[ss[0]][t] for t, ss in appearances.items()
                 if len(ss) == 1 and ss[0] < last_season and t not in new_teams}
    if len(reference) < MIN_NEWCOMER_REFERENCE:
        reference.update({t: strengths[last_season][t] for t in elite[last_season] if t not in new_teams})
    if len(reference) < MIN_NEWCOMER_REFERENCE:
        weakest = sorted(elite[last_season], key=lambda t: sum(strengths[last_season][t]))
        for t in weakest[:MIN_NEWCOMER_REFERENCE - len(reference)]:
            reference.setdefault(t, strengths[last_season][t])
    return np.mean(list(reference.values()), axis=0), sorted(reference)


def carry_over_prior(strengths, elite, last_season, last_draws, new_teams, shrink):
    newcomer_mean, reference = newcomer_base(strengths, elite, last_season, new_teams)
    newcomer = shrink * newcomer_mean
    att_mu, def_mu, sd, source = [], [], [], []
    for t in new_teams:
        if t in elite[last_season]:
            base, label, team_sd = shrink * np.array(strengths[last_season][t]), "stayed", RETURNING_SD
        else:
            seasons_played = [s for s in sorted(elite) if t in elite[s]]
            team_sd = PROMOTED_SD
            if seasons_played:
                last = seasons_played[-1]
                weight = shrink ** (last_season + 1 - last)
                base = weight * np.array(strengths[last][t]) + (1 - weight) * newcomer
                label = f"returning (last in {last}, weight {weight:.3f})"
            else:
                base, label = newcomer, "new (newcomer value)"
        att_mu.append(base[0]); def_mu.append(base[1]); sd.append(team_sd); source.append(label)
    att_mu, def_mu, sd = np.array(att_mu), np.array(def_mu), np.array(sd)
    return {"teams": list(new_teams), "source": source,
            "att_mu": att_mu - att_mu.mean(), "att_sd": sd, "def_mu": def_mu - def_mu.mean(), "def_sd": sd.copy(),
            "home_mu": float(last_draws["home"].mean()), "home_sd": 0.1,
            "int_mu": float(last_draws["intercept"].mean()), "int_sd": 0.2}


def chained_prior_from(history_data, seasons, next_teams, shrink):
    """Fit every edition in `seasons` in order (all its matches, second-level
    sections included) and return the prior for the next edition."""
    prior = flat_prior(season_teams(history_data[seasons[0]]), FIRST_SEASON_SD)
    team_lists = [season_teams(history_data[s]) for s in seasons[1:]] + [list(next_teams)]
    strengths, elite = {}, {}
    for s, nxt in zip(seasons, team_lists):
        print(f"  fitting {s} ({len(history_data[s])} matches)")
        draws = fit_model(history_data[s], prior)
        strengths[s] = season_strengths(draws, prior["teams"])
        elite[s] = league_teams(history_data[s])
        prior = carry_over_prior(strengths, elite, s, draws, nxt, shrink)
    return prior


# --------------------------------------------------------------------------
# Backtest (walk-forward by week)
# --------------------------------------------------------------------------
def outcome_probs(draws, home_idx, away_idx):
    lam_h = np.clip(np.exp(draws["intercept"][:, None] + draws["home"][:, None]
                           + draws["att"][:, home_idx] - draws["def"][:, away_idx]), 0.05, 8.0)
    lam_a = np.clip(np.exp(draws["intercept"][:, None] + draws["att"][:, away_idx]
                           - draws["def"][:, home_idx]), 0.05, 8.0)
    g = np.arange(MAX_GOALS + 1)
    joint = poisson.pmf(g, lam_h[..., None])[..., :, None] * poisson.pmf(g, lam_a[..., None])[..., None, :]
    joint = joint / joint.sum(axis=(-2, -1), keepdims=True)
    lower = np.tril(np.ones((MAX_GOALS + 1, MAX_GOALS + 1)), -1)
    p = np.stack([(joint * m).sum(axis=(-2, -1)) for m in (lower, np.eye(MAX_GOALS + 1), lower.T)], axis=-1)
    return p.mean(axis=0)


def backtest(history_data, season, prior, label):
    df = history_data[season]
    team_to_idx = {t: i for i, t in enumerate(prior["teams"])}
    df = df[df["home_team"].isin(team_to_idx) & df["away_team"].isin(team_to_idx)]
    blocks = df.groupby("block")["date"].min().sort_values().index
    rows = []
    for i, block in enumerate(blocks):
        test = df[df["block"] == block]
        train = df[df["date"] < test["date"].min()]
        draws = fit_model(train, prior, seed=i)
        probs = outcome_probs(draws, test["home_team"].map(team_to_idx).values,
                              test["away_team"].map(team_to_idx).values)
        result = np.where(test["home_score"] > test["away_score"], 0,
                          np.where(test["home_score"] == test["away_score"], 1, 2))
        rows.append(pd.DataFrame({"model": label, "season": season, "block": block, "stage": test["stage"].values,
                                  "result": result, "p_home": probs[:, 0], "p_draw": probs[:, 1],
                                  "p_away": probs[:, 2]}))
    out = pd.concat(rows, ignore_index=True)
    assert not out[["p_home", "p_draw", "p_away"]].isna().any().any()
    print(f"[{label}] {season}: {len(out)} matches in {len(blocks)} weeks")
    return out


def add_scores(preds):
    p = preds[["p_home", "p_draw", "p_away"]].to_numpy()
    onehot = np.eye(3)[preds["result"].to_numpy()]
    preds = preds.copy()
    preds["log_loss"] = -np.log(np.clip((p * onehot).sum(axis=1), 1e-12, 1))
    preds["brier"] = ((p - onehot) ** 2).sum(axis=1)
    preds["rps"] = (((np.cumsum(p, axis=1) - np.cumsum(onehot, axis=1))[:, :2]) ** 2).sum(axis=1) / 2
    return preds


def summarize(preds):
    return (preds.groupby("model")[["log_loss", "brier", "rps"]].mean()
            .assign(matches=preds.groupby("model").size()).sort_values("log_loss").round(4))


# --------------------------------------------------------------------------
# Simulation building blocks
# --------------------------------------------------------------------------
class Sim:
    """Holds one posterior draw per simulation and plays matches between team
    indices (arrays of shape (n_sims,) or (n_sims, n_matches))."""

    def __init__(self, draws, n_sims, seed=42):
        self.rng = np.random.default_rng(seed)
        self.n = n_sims
        self.idx = np.arange(n_sims)
        pick = self.rng.integers(0, len(draws["home"]), size=n_sims)
        self.att, self.dfn = draws["att"][pick], draws["def"][pick]
        self.intercept, self.home = draws["intercept"][pick], draws["home"][pick]
        self.n_teams = self.att.shape[1]

    def goals(self, home, away):
        rows = self.idx if home.ndim == 1 else self.idx[:, None]
        icpt = self.intercept if home.ndim == 1 else self.intercept[:, None]
        hadv = self.home if home.ndim == 1 else self.home[:, None]
        lam_h = np.exp(icpt + hadv + self.att[rows, home] - self.dfn[rows, away])
        lam_a = np.exp(icpt + self.att[rows, away] - self.dfn[rows, home])
        return self.rng.poisson(lam_h), self.rng.poisson(lam_a)

    # ----- schedules -------------------------------------------------------
    def schedule(self, teams, kind, games_per_team=None, n_patterns=400):
        """Home/away index arrays (n_sims, n_matches) among `teams` (array of
        team indices, same for every simulation).
        kind: 'double' (home and away), 'single' (one match per pair, home drawn
        at random), 'partial' (each club meets `games_per_team` different
        opponents, as in first phases played in groups or with a draw)."""
        teams = np.asarray(teams)
        k = len(teams)
        if kind == "double":
            pairs = [(a, b) for a in range(k) for b in range(k) if a != b]
            h = np.tile(teams[[p[0] for p in pairs]], (self.n, 1))
            a = np.tile(teams[[p[1] for p in pairs]], (self.n, 1))
            return h, a
        if kind == "single":
            pairs = np.array([(a, b) for a in range(k) for b in range(a + 1, k)])
            flip = self.rng.random((self.n, len(pairs))) < 0.5
            h = np.where(flip, teams[pairs[:, 1]], teams[pairs[:, 0]])
            a = np.where(flip, teams[pairs[:, 0]], teams[pairs[:, 1]])
            return h, a
        patterns = [self._partial_pattern(k, games_per_team) for _ in range(n_patterns)]
        which = self.rng.integers(0, n_patterns, size=self.n)
        pat = np.stack(patterns)[which]
        return teams[pat[..., 0]], teams[pat[..., 1]]

    def _partial_pattern(self, k, rounds):
        """`rounds` rounds of the circle method on a shuffled order: every club
        plays `rounds` different opponents (k even; with k odd one club rests)."""
        order = list(self.rng.permutation(k))
        if k % 2:
            order.append(-1)
        m = len(order)
        out = []
        for r in range(rounds):
            for i in range(m // 2):
                a, b = order[i], order[m - 1 - i]
                if a >= 0 and b >= 0:
                    out.append((a, b) if self.rng.random() < 0.5 else (b, a))
            order = [order[0]] + [order[-1]] + order[1:-1]
        return np.array(out)

    # ----- tables ------------------------------------------------------------
    def table(self, home, away, gh, ga):
        n_sims = home.shape[0]
        pts = np.zeros((n_sims, self.n_teams)); wins = np.zeros_like(pts)
        gd = np.zeros_like(pts); gf = np.zeros_like(pts); played = np.zeros_like(pts)
        rows = np.repeat(self.idx[:, None], home.shape[1], axis=1)
        for side, opp, g, o in ((home, away, gh, ga), (away, home, ga, gh)):
            np.add.at(pts, (rows, side), np.where(g > o, 3, np.where(g == o, 1, 0)))
            np.add.at(wins, (rows, side), g > o)
            np.add.at(gd, (rows, side), g - o)
            np.add.at(gf, (rows, side), g)
            np.add.at(played, (rows, side), 1)
        return {"pts": pts, "wins": wins, "gd": gd, "gf": gf, "played": played}

    def rank(self, tab, teams):
        """Order of `teams` per simulation: points, wins, goal difference, goals
        scored, then a draw of lots. Returns (n_sims, len(teams)) team indices."""
        teams = np.asarray(teams)
        score = (tab["pts"][:, teams] * 1e9 + tab["wins"][:, teams] * 1e6
                 + (tab["gd"][:, teams] + 500) * 1e3 + tab["gf"][:, teams]
                 + self.rng.random((self.n, len(teams))))
        return teams[np.argsort(-score, axis=1)]

    # ----- knockout -----------------------------------------------------------
    def tie(self, better, worse, legs):
        """Better seed hosts the single match, or the second leg. Draws go to
        penalties (50/50). Returns (winner, loser)."""
        if legs == 1:
            gb, gw = self.goals(better, worse)
        else:
            g1w, g1b = self.goals(worse, better)
            g2b, g2w = self.goals(better, worse)
            gb, gw = g1b + g2b, g1w + g2w
        pens = self.rng.random(self.n) < 0.5
        b_wins = (gb > gw) | ((gb == gw) & pens)
        return np.where(b_wins, better, worse), np.where(b_wins, worse, better)

    def bracket(self, order, rounds):
        """Knockout from a first-phase order (n_sims, n) of team indices.
        rounds: list of dicts {"name", "legs", "ties": [(a, b), ...]} where an int
        is a seed (1 = first place) and "W<i>" the winner of tie i of the round
        before. The better seed of each tie hosts. Returns the teams that reached
        each round ({name: [arrays]}), the champion and the runner-up."""
        pos = np.full((self.n, self.n_teams), 10_000)
        pos[self.idx[:, None], order] = np.arange(order.shape[1])
        reached, winners, losers = {}, [], []
        for rnd in rounds:
            new_w, new_l, entrants = [], [], []
            for a, b in rnd["ties"]:
                ta = order[:, a - 1] if isinstance(a, int) else winners[int(a[1:])]
                tb = order[:, b - 1] if isinstance(b, int) else winners[int(b[1:])]
                a_better = pos[self.idx, ta] < pos[self.idx, tb]
                better, worse = np.where(a_better, ta, tb), np.where(a_better, tb, ta)
                w, l = self.tie(better, worse, rnd["legs"])
                new_w.append(w); new_l.append(l); entrants += [ta, tb]
            reached[rnd["name"]] = entrants
            winners, losers = new_w, new_l
        return reached, winners[0], losers[0]

    def share(self, arrays):
        counts = np.zeros(self.n_teams)
        for a in arrays:
            counts += np.bincount(a, minlength=self.n_teams)
        return counts / self.n * 100


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
CATEGORIES = [
    ("champion", "Campeão", "#2ecc71", "white"),
    ("runner_up", "Vice", "#27ae60", "white"),
    ("semi_out", "Semifinal", "#f1c40f", "black"),
    ("quarter_out", "Quartas", "#3498db", "white"),
    ("no_knockout", "Sem mata-mata", "#95a5a6", "black"),
    ("relegated", "Rebaixamento", "#e74c3c", "white"),
]


def outcome_shares(p_knockout, p_semi, p_final, p_champion, p_relegated):
    return pd.DataFrame({
        "champion": p_champion, "runner_up": p_final - p_champion, "semi_out": p_semi - p_final,
        "quarter_out": p_knockout - p_semi, "no_knockout": 100 - p_knockout - p_relegated,
        "relegated": p_relegated})


def write_page(outcomes, expected_points, title, subtitle, footer, path):
    plot = outcomes.assign(score=outcomes["champion"] * 1000 + expected_points).sort_values("score")
    labels = [f"{len(plot) - i}º {t}" for i, t in enumerate(plot.index)]
    fig = go.Figure()
    for col, label, color, text_color in CATEGORIES:
        values = plot[col].to_numpy()
        if values.max() < 0.005:
            continue
        fig.add_trace(go.Bar(name=label, y=labels, x=values, orientation="h", marker_color=color,
                             text=[f"{v:.0f}%" if v >= 4 else "" for v in values], textposition="inside",
                             insidetextanchor="middle", textfont={"color": text_color, "size": 11},
                             hovertemplate=f"%{{y}}<br>{label}: <b>%{{x:.2f}}%</b><extra></extra>"))
    fig.update_layout(barmode="stack", title={"text": f"<b>{title}</b><br><sup>{subtitle}</sup>", "x": 0.5},
                      xaxis={"range": [0, 100], "title": "Probabilidade (%)", "ticksuffix": "%"},
                      yaxis={"automargin": True}, plot_bgcolor="white",
                      legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.1},
                      height=max(520, 34 * len(plot) + 200), margin={"l": 20, "r": 20, "t": 90, "b": 60},
                      uniformtext={"minsize": 8, "mode": "hide"})
    chart = fig.to_html(full_html=False, include_plotlyjs="cdn", config={"displaylogo": False, "responsive": True})
    page = (f"<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'><title>{title}</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:16px;color:#222}"
            "footer{font-size:13px;color:#666;margin-top:12px}</style></head><body>"
            f"{chart}<footer>{footer}</footer></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return chart


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in obj.items()}, f, indent=1)


def load_json(path):
    with open(path) as f:
        data = json.load(f)
    return {k: (np.array(v) if k in ("att_mu", "att_sd", "def_mu", "def_sd") else v) for k, v in data.items()}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path
