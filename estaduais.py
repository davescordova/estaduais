"""Estaduais 2027: daily title, knockout and relegation probabilities for 26
Brazilian state championships (São Paulo has its own repository).

For each state:
1. finds out which clubs play in 2027, from the fixture in data/fixtures/ or,
   without it, from the clubs listed in the ESPN results table;
2. builds the chained prior for those clubs from the strengths of the
   2020–2026 editions saved in data/banks/;
3. fits the Poisson model on the 2027 matches already played;
4. simulates the rest of the season (first phase and knockout);
5. writes site/estaduais.json, the page and a dated CSV snapshot.
"""

import json
import os
import shutil
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

import jax

jax.config.update("jax_platform_name", "cpu")

import numpy as np
import pandas as pd
import requests

import estaduais_lib as L
from formats import SPECS

SEASON = 2027
N_SIMS = 20_000
MIN_TEAMS = 4
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
ESPN_DATES = f"{SEASON}0101-{SEASON}0531"
OFFLINE = os.environ.get("ESTADUAIS_OFFLINE") == "1"
LOCAL_TZ = ZoneInfo("America/Sao_Paulo")

DATA_DIR = "data"
BANK_DIR = os.path.join(DATA_DIR, "banks")
FIXTURE_DIR = os.path.join(DATA_DIR, "fixtures")
HISTORY_DIR = os.path.join(DATA_DIR, "history")
SITE_DIR = "site"
PAULISTAO_URL = "https://davescordova.github.io/paulistao/"

STATE_NAMES = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas", "BA": "Bahia", "CE": "Ceará",
    "DF": "Distrito Federal", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul", "MG": "Minas Gerais", "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
    "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul", "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina", "SP": "São Paulo",
    "SE": "Sergipe", "TO": "Tocantins",
}

# ESPN name (normalized) -> club name used in data/banks/. Add a line here when
# the log says that an ESPN club was not recognized but has played before.
ALIASES = {
    "atletico mineiro": "Atletico-MG", "america mineiro": "America MG", "athletico paranaense": "Athletico-PR",
    "atletico goianiense": "Atletico-GO", "operario ferroviario": "Operario", "sport recife": "Sport Recife",
}

# Club names shown on the page (data uses Soccerway spelling, without accents).
DISPLAY_NAMES = {
    "Atletico Santa Rita": "Atlético Santa Rita", "Cruzeiro PB": "Cruzeiro-PB", "Barcelona de Ilheus": "Barcelona de Ilhéus",
    "Galicia": "Galícia", "Paranavai": "Paranavaí", "Concordia": "Concórdia", "Maracana": "Maracanã",
    "Villa Nova MG": "Villa Nova-MG", "Democrata SL": "Democrata-SL", "Atl. Cajazeirense": "Atlético-PB",
    "America MG": "América-MG", "America SE": "América-SE", "America-RN": "América-RN", "Anapolis": "Anápolis",
    "Araguaina": "Araguaína", "Atletico Gloriense": "Atlético Gloriense", "Atletico-GO": "Atlético-GO",
    "Atletico-MG": "Atlético-MG", "Atletico-PI": "Atlético-PI", "Avai": "Avaí", "Aguia De Maraba": "Águia de Marabá",
    "Amazonia IFC": "Amazônia Independente", "Bare": "Baré", "Botafogo PB": "Botafogo-PB", "Botafogo RJ": "Botafogo",
    "Cameta": "Cametá", "Camboriu": "Camboriú", "Capitao Poco": "Capitão Poço", "Ceara": "Ceará",
    "Ceilandia": "Ceilândia", "Chapecoense-SC": "Chapecoense", "Confianca": "Confiança", "Criciuma": "Criciúma",
    "Cuiaba": "Cuiabá", "Decisao": "Decisão", "Desportiva Ferroviaria": "Desportiva Ferroviária",
    "EC Sao Jose": "São José-RS", "Ferroviario": "Ferroviário", "Foz do Iguacu": "Foz do Iguaçu",
    "Goias": "Goiás", "Gremio": "Grêmio", "Guapore": "Guaporé", "Guarany de Bage": "Guarany de Bagé",
    "Humaita": "Humaitá", "Independencia": "Independência", "Itabaiana": "Itabaiana", "Jacuipense": "Jacuipense",
    "Jequie": "Jequié", "Ji-Parana": "Ji-Paraná", "Juazeirense": "Juazeirense", "Maranhao": "Maranhão",
    "Marcilio Dias": "Marcílio Dias", "Maringa FC": "Maringá", "Nautico": "Náutico", "Nautico FC": "Náutico-RR",
    "Nova Iguacu": "Nova Iguaçu", "Oratorio": "Oratório", "Operario": "Operário-PR", "Operario MS": "Operário-MS",
    "Operario VG": "Operário VG", "Paranoa": "Paranoá", "Piaui": "Piauí", "Porto Vitoria": "Porto Vitória",
    "Princesa do Solimoes": "Princesa do Solimões", "Quixada": "Quixadá", "Real Brasilia": "Real Brasília",
    "Sampaio Correa": "Sampaio Corrêa", "Sampaio Correa FE": "Sampaio Corrêa-RJ", "Sao Jose": "São José-AP",
    "Sao Joseense": "São Joseense", "Sao Raimundo PA": "São Raimundo-PA", "Sao Raimundo RR": "São Raimundo-RR",
    "SER Caxias": "Caxias", "Tocantinopolis": "Tocantinópolis", "Uberlandia": "Uberlândia",
    "Uniao Carmolandense": "União Carmolandense", "Uniao Rondonopolis": "União Rondonópolis", "Vitoria": "Vitória",
    "Vitoria ES": "Vitória-ES", "Academica Vitoria": "Acadêmica Vitória", "Aparecidense": "Aparecidense",
}

STOP_WORDS = {"ec", "fc", "sc", "ac", "ca", "se", "club", "clube", "esporte", "futebol", "de", "da", "do"}


def display(team):
    return DISPLAY_NAMES.get(team, team)


def normalize(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    for ch in "-./()'":
        text = text.replace(ch, " ")
    return " ".join(w for w in text.split() if w not in STOP_WORDS)


# --------------------------------------------------------------------------
# Which clubs play in 2027
# --------------------------------------------------------------------------
def known_clubs(bank, cfg):
    clubs = set(cfg["stayed_2027"]) | set(cfg.get("teams_2027", []))
    for season in bank["strengths"].values():
        clubs |= set(season)
    return sorted(clubs)


def match_club(name, clubs):
    """ESPN club name -> club name of the bank, or None when it is a new club."""
    key = normalize(name)
    if key in ALIASES:
        return ALIASES[key]
    by_key = {normalize(c): c for c in clubs}
    if key in by_key:
        return by_key[key]
    words = set(key.split())
    candidates = [c for k, c in by_key.items() if k and (set(k.split()) <= words or words <= set(k.split()))]
    if len(candidates) != 1:
        candidates = [c for k, c in by_key.items() if same_initials(key, k)]
    return candidates[0] if len(candidates) == 1 else None


def same_initials(a, b):
    """'operario varzea grandense' and 'operario vg': same first word, and the
    other words of one are the initials of the other's."""
    wa, wb = a.split(), b.split()
    if len(wa) < 2 or len(wb) < 2 or wa[0] != wb[0]:
        return False
    ia, ib = "".join(w[0] for w in wa[1:]), "".join(w[0] for w in wb[1:])
    return "".join(wa[1:]) == ib or "".join(wb[1:]) == ia


def fetch_espn(slug, clubs):
    """2027 matches (played and scheduled) from the ESPN results table."""
    columns = ["date", "home_team", "away_team", "home_goals", "away_goals", "completed"]
    if slug is None or OFFLINE:
        return pd.DataFrame(columns=columns), []
    response = requests.get(ESPN_URL.format(slug=slug), params={"dates": ESPN_DATES, "limit": 500}, timeout=30)
    if response.status_code != 200:
        print(f"  ESPN {slug} answered {response.status_code}")
        return pd.DataFrame(columns=columns), []
    rows, new_names = [], []
    for event in response.json().get("events", []):
        competition = event["competitions"][0]
        sides = {c["homeAway"]: c for c in competition["competitors"]}
        names = []
        for side in ("home", "away"):
            espn_name = sides[side]["team"]["displayName"]
            club = match_club(espn_name, clubs)
            if club is None:
                club = espn_name
                new_names.append(espn_name)
            names.append(club)
        completed = bool(competition["status"]["type"]["completed"])
        rows.append({
            "date": pd.Timestamp(event["date"]).tz_convert(LOCAL_TZ).tz_localize(None),
            "home_team": names[0], "away_team": names[1],
            "home_goals": int(sides["home"]["score"]) if completed else np.nan,
            "away_goals": int(sides["away"]["score"]) if completed else np.nan,
            "completed": completed,
        })
    events = pd.DataFrame(rows, columns=columns).sort_values("date").reset_index(drop=True)
    print(f"  ESPN {slug}: {len(events)} matches, {int(events['completed'].sum())} played")
    return events, sorted(set(new_names))


def load_fixture(state):
    path = os.path.join(FIXTURE_DIR, f"{state}_{SEASON}.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["date"])


def first_phase_size(n_teams, kind, k):
    if kind == "single":
        return n_teams * (n_teams - 1) // 2
    if kind == "double":
        return n_teams * (n_teams - 1)
    if kind == "cross":
        return (n_teams // 2) ** 2
    return n_teams * k // 2


def resolve_season(state, cfg, spec, bank):
    """Clubs, fixture and played matches of 2027, checked against the results table."""
    clubs = known_clubs(bank, cfg)
    events, new_names = fetch_espn(cfg["espn"], clubs)
    fixture = load_fixture(state)
    kind, k = spec["first"]
    if "teams_2027" in cfg:
        default, default_source = sorted(cfg["teams_2027"]), "lista de clubes da federação"
    else:
        default = sorted(cfg["stayed_2027"] + [f"Promovido {i + 1}" for i in range(cfg["n_promoted"])])
        default_source = "clubes de 2026 menos os rebaixados, mais os promovidos"

    if fixture is not None:
        teams, source = L.season_teams(fixture), "tabela em data/fixtures"
        if len(events):
            done = events[events["completed"]].drop_duplicates(["home_team", "away_team"])
            scores = done.set_index(["home_team", "away_team"])[["home_goals", "away_goals"]]
            for i, row in fixture.iterrows():
                key = (row["home_team"], row["away_team"])
                if pd.isna(row["home_goals"]) and key in scores.index:
                    fixture.loc[i, ["home_goals", "away_goals"]] = scores.loc[key].to_numpy()
    elif len(events) and len(set(events["home_team"]) | set(events["away_team"])) >= MIN_TEAMS:
        n_first = first_phase_size(len(set(events["home_team"]) | set(events["away_team"])), kind, k)
        first = events.iloc[:n_first]
        teams, source = sorted(set(first["home_team"]) | set(first["away_team"])), "tabela de resultados da ESPN"
        fixture = first.reset_index(drop=True) if len(events) >= n_first else None
    else:
        teams, source = default, default_source

    if teams != default:
        entered = [t for t in teams if t not in default]
        left = [t for t in default if t not in teams and not t.startswith("Promovido")]
        print(f"  clubs from the {source}: in {entered or '-'}, out {left or '-'}")
    if new_names:
        print(f"  not recognized (new club, or add to ALIASES): {new_names}")

    if fixture is not None:
        played = fixture.dropna(subset=["home_goals", "away_goals"])
    else:
        played = events[events["completed"]] if len(events) else events
    played = played.rename(columns={"home_goals": "home_score", "away_goals": "away_score"})
    return teams, source, fixture, played


# --------------------------------------------------------------------------
# Prior, fit and simulation
# --------------------------------------------------------------------------
def prior_from_bank(bank, teams):
    strengths = {int(s): {t: tuple(v) for t, v in season.items()} for s, season in bank["strengths"].items()}
    elite = {int(s): list(v) for s, v in bank["elite"].items()}
    last_draws = {"home": np.array([bank["home_mu"]]), "intercept": np.array([bank["int_mu"]])}
    return L.carry_over_prior(strengths, elite, bank["last_season"], last_draws, teams, bank["shrink"])


def cross_schedule(sim, group_a, group_b):
    """Every club of one group meets every club of the other once, home drawn at random."""
    pairs = np.array([(a, b) for a in group_a for b in group_b])
    flip = sim.rng.random((sim.n, len(pairs))) < 0.5
    return np.where(flip, pairs[:, 1], pairs[:, 0]), np.where(flip, pairs[:, 0], pairs[:, 1])


def cross_order(sim, tab, group_a, group_b):
    """Each group ranked apart, then interleaved: A1, B1, A2, B2, ..."""
    order_a, order_b = sim.rank(tab, group_a), sim.rank(tab, group_b)
    return np.stack([order_a, order_b], axis=2).reshape(sim.n, -1)


def groups_of(cfg, teams):
    team_to_idx = {t: i for i, t in enumerate(teams)}
    groups = cfg["groups_2027"]
    return np.array([team_to_idx[t] for t in groups["A"]]), np.array([team_to_idx[t] for t in groups["B"]])


def simulate(spec, cfg, teams, fixture, draws):
    kind, k = spec["first"]
    team_to_idx = {t: i for i, t in enumerate(teams)}
    sim = L.Sim(draws, N_SIMS)
    all_idx = np.arange(len(teams))
    if kind == "cross":
        group_a, group_b = groups_of(cfg, teams)
    if fixture is None and kind == "cross":
        home, away = cross_schedule(sim, group_a, group_b)
        gh, ga = sim.goals(home, away)
    elif fixture is None:
        home, away = sim.schedule(all_idx, kind, k)
        gh, ga = sim.goals(home, away)
    else:
        home = np.tile(fixture["home_team"].map(team_to_idx).to_numpy(), (N_SIMS, 1))
        away = np.tile(fixture["away_team"].map(team_to_idx).to_numpy(), (N_SIMS, 1))
        gh, ga = sim.goals(home, away)
        real_h = fixture["home_goals"].fillna(-1).to_numpy(dtype=int)
        real_a = fixture["away_goals"].fillna(-1).to_numpy(dtype=int)
        gh = np.where(real_h >= 0, real_h, gh)
        ga = np.where(real_a >= 0, real_a, ga)
    tab = sim.table(home, away, gh, ga)
    order = cross_order(sim, tab, group_a, group_b) if kind == "cross" else sim.rank(tab, all_idx)
    reached, champion, _ = sim.bracket(order, spec["ko"])
    seeds = sorted({s for r in spec["ko"] for t in r["ties"] for s in t if isinstance(s, int)})
    probs = {
        "expected_points": tab["pts"].mean(axis=0),
        "knockout": sim.share([order[:, s - 1] for s in seeds]),
        "semifinal": sim.share(reached["semifinal"]),
        "final": sim.share(reached["final"]),
        "champion": sim.share([champion]),
        "relegation": sim.share([order[:, -i] for i in range(1, cfg["n_relegated"] + 1)]),
    }
    assert abs(probs["champion"].sum() - 100) < 1e-6
    return probs


def run_state(state, cfg):
    spec = SPECS[state]
    print(f"{spec['name']}:")
    with open(os.path.join(BANK_DIR, f"{state}.json"), encoding="utf-8") as f:
        bank = json.load(f)
    teams, source, fixture, played = resolve_season(state, cfg, spec, bank)
    prior = prior_from_bank(bank, teams)
    draws = L.fit_model(played, prior)
    probs = simulate(spec, cfg, teams, fixture, draws)
    rows = sorted(([display(t), round(float(probs["expected_points"][i]), 1)]
                   + [round(float(probs[c][i]), 2) for c in ("knockout", "semifinal", "final", "champion", "relegation")]
                   for i, t in enumerate(teams)), key=lambda r: (-r[5], -r[1]))
    print(f"  {len(played)} matches played, favourite {rows[0][0]} {rows[0][5]:.1f}%")
    return {"league": cfg["league"], "shrink": cfg["shrink"], "ll_chain": cfg["backtest_2026"]["history"],
            "ll_base": cfg["backtest_2026"]["baseline"], "format": spec["text"], "teams_source": source,
            "fixture": fixture is not None, "played": int(len(played)), "rows": rows}


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def write_outputs(results, updated_at):
    with open(os.path.join(DATA_DIR, "brazil_map.json"), encoding="utf-8") as f:
        brazil = json.load(f)
    with open(os.path.join(DATA_DIR, "states.json"), encoding="utf-8") as f:
        configs = json.load(f)
    states = {}
    for uf, name in STATE_NAMES.items():
        entry = {"uf": uf, "state": name, "d": brazil["paths"][uf]}
        if uf == "SP":
            entry.update(league="Paulistão", link=PAULISTAO_URL)
        else:
            state = next(s for s, c in configs.items() if c["uf"] == uf)
            entry.update(slug=state, **results.get(state, {"league": configs[state]["league"], "rows": []}))
        states[uf] = entry
    os.makedirs(SITE_DIR, exist_ok=True)
    with open(os.path.join(SITE_DIR, "estaduais.json"), "w", encoding="utf-8") as f:
        json.dump({"updated": updated_at.strftime("%d/%m/%Y %H:%M"), "season": SEASON, "states": states}, f,
                  ensure_ascii=False, separators=(",", ":"))
    shutil.copy(os.path.join("web", "index.html"), os.path.join(SITE_DIR, "index.html"))

    columns = ["team", "expected_points", "knockout", "semifinal", "final", "champion", "relegation"]
    table = pd.concat([pd.DataFrame(r["rows"], columns=columns).assign(state=s) for s, r in results.items()])
    table = table[["state"] + columns]
    table.to_csv(os.path.join(SITE_DIR, "probabilities.csv"), index=False)
    os.makedirs(HISTORY_DIR, exist_ok=True)
    table.to_csv(os.path.join(HISTORY_DIR, f"estaduais_{updated_at:%Y-%m-%d}.csv"), index=False)


def main():
    with open(os.path.join(DATA_DIR, "states.json"), encoding="utf-8") as f:
        configs = json.load(f)
    only = os.environ.get("ESTADUAIS_ONLY")
    results = {s: run_state(s, c) for s, c in configs.items() if only is None or s in only.split(",")}
    write_outputs(results, datetime.now(LOCAL_TZ))
    print(f"Done: {len(results)} championships")


if __name__ == "__main__":
    main()
