r"""Фильтр аннотаторов и согласие на синтетических метках (предложения 2 и 3).

Три таблицы в ``results/prelim/``:

* ``filter_rules.csv`` — $\gamma_1$, $\gamma_0$ и $\pi_G$ для правил ``one``, ``majority``, ``unanimity`` по сетке
  $\varepsilon = \beta$ при трёх условиях: независимые ошибки, коррелированные ошибки ($\eta$), пул из 15
  аннотаторов со случайными тройками; теория (точные формулы), граница предложения 2 и моделирование
  (точные интервалы Клоппера — Пирсона для $\gamma_1$, $\gamma_0$);
* ``agreement_alpha.csv`` — ожидаемое ($n \to \infty$) и смоделированное $\alpha_G$ Криппендорфа по метке
  статичности для долей $\pi$ и числа записей $n$, вероятность пройти порог $0{,}67$;
* ``estimation.csv`` и ``estimation_reps.csv`` — оценки $(\hat\pi, \hat\varepsilon, \hat\beta)$ и $\hat\pi_G$ по частотам
  числа голосов (EM, предложение 3) в зависимости от числа записей: квантили по повторам и сами повторы.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from code.prelim import RESULTS_DIR
from code.prelim import annotator_model as am
from code.audit.common import write_csv

RULE_ORDER = ("one", "majority", "unanimity")


def _g(x: float) -> float:
    """Округление до 7 значащих цифр: таблицы не зависят от последних битов плавающей арифметики."""
    return float(f"{x:.7g}")


def _cp(hits: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Точный интервал Клоппера — Пирсона для доли ``hits / n``."""
    from scipy.stats import beta

    a = (1 - level) / 2
    lo = beta.ppf(a, hits, n - hits + 1) if hits > 0 else 0.0
    hi = beta.ppf(1 - a, hits + 1, n - hits) if hits < n else 1.0
    return float(lo), float(hi)


def pool_rates(eps: float, size: int) -> np.ndarray:
    r"""Вероятности ошибок пула: равномерная сетка на $[0, 2\varepsilon]$, среднее ровно $\varepsilon$."""
    return np.linspace(0.0, 2.0 * eps, size)


def _passes(k: np.ndarray, rule: str) -> np.ndarray:
    R, m = am.RULES[rule]
    return k >= m


def rules_table(cfg: dict, seed: int) -> list[dict]:
    fc = cfg["filter"]
    pi, n_mc, rho, size = fc["pi"], int(fc["n_mc"]), fc["rho"], int(fc["pool_size"])
    rows = []
    for i, eps in enumerate(fc["eps_grid"]):
        beta = eps
        for j, cond in enumerate(("independent", "correlated", "pool")):
            rng = np.random.default_rng([seed, 1, i, j])
            kw: dict = {}
            if cond == "correlated":
                kw = {"rho": rho}
            elif cond == "pool":
                kw = {"pool_eps": pool_rates(eps, size), "pool_beta": pool_rates(beta, size)}
            # моделирование по классам: n_mc нестатических и n_mc статических записей
            votes1, _ = am.simulate_votes(rng, n_mc, 1.0, eps, beta, **kw)
            votes0, _ = am.simulate_votes(rng, n_mc, 0.0, eps, beta, **kw)
            for rule in RULE_ORDER:
                R, _m = am.RULES[rule]
                k1 = votes1[:, :R].sum(axis=1)
                k0 = votes0[:, :R].sum(axis=1)
                h1, h0 = int(_passes(k1, rule).sum()), int(_passes(k0, rule).sum())
                if cond == "pool":
                    g1, g0 = am.pool_gammas(kw["pool_eps"], kw["pool_beta"], rule)
                else:
                    g1, g0 = am.gammas(eps, beta, rule, rho=kw.get("rho", 0.0))
                g1_mc, g0_mc = h1 / n_mc, h0 / n_mc
                lo1, hi1 = _cp(h1, n_mc)
                pig_mc = pi * g1_mc / (pi * g1_mc + (1 - pi) * g0_mc) if g1_mc + g0_mc > 0 else float("nan")
                rows.append({
                    "condition": cond, "rule": rule, "pi": pi, "eps": eps, "beta": beta,
                    "rho": rho if cond == "correlated" else 0.0,
                    "gamma1": _g(g1), "gamma0": _g(g0),
                    "pi_g": _g(pi * g1 / (pi * g1 + (1 - pi) * g0)),
                    "pi_g_bound": _g(am.pi_g_bound(pi, eps, beta, rule)),
                    "loss_static": _g(1 - g0),
                    "n_mc": n_mc, "hits1": h1, "hits0": h0,
                    "gamma1_mc": _g(g1_mc), "gamma1_mc_low": _g(lo1), "gamma1_mc_high": _g(hi1),
                    "gamma0_mc": _g(g0_mc), "pi_g_mc": _g(pig_mc),
                    "pi_g_mc_low": _g(pi * lo1 / (pi * lo1 + (1 - pi) * g0_mc)),
                    "pi_g_mc_high": _g(pi * hi1 / (pi * hi1 + (1 - pi) * g0_mc)),
                })
    return rows


def _alpha(votes: np.ndarray) -> float:
    """$\\alpha$ Криппендорфа, номинальная шкала, матрица аннотаторы × записи (как в ``agreement.py``)."""
    import krippendorff

    data = votes.T.astype(float)
    if np.all(data == data[0, 0]):
        return float("nan")
    return float(krippendorff.alpha(reliability_data=data, level_of_measurement="nominal"))


def alpha_table(cfg: dict, seed: int) -> list[dict]:
    ac = cfg["agreement"]
    rows = []
    for i, pi in enumerate(ac["pis"]):
        for j, eps in enumerate(ac["eps_grid"]):
            for c, cond in enumerate(("independent", "correlated")):
                rho = ac["rho"] if cond == "correlated" else 0.0
                for t, n in enumerate(ac["n_records"]):
                    rng = np.random.default_rng([seed, 2, i, j, c, t])
                    alphas = np.array([
                        _alpha(am.simulate_votes(rng, int(n), pi, eps, eps, rho=rho)[0])
                        for _ in range(int(ac["n_rep"]))
                    ])
                    ok = alphas[~np.isnan(alphas)]
                    rows.append({
                        "condition": cond, "pi": pi, "eps": eps, "beta": eps, "rho": rho, "n_records": int(n),
                        "alpha_expected": _g(am.expected_alpha(pi, eps, eps, rho)),
                        "alpha_mean": _g(ok.mean()), "alpha_q05": _g(np.quantile(ok, 0.05)),
                        "alpha_q95": _g(np.quantile(ok, 0.95)),
                        "p_pass": _g((ok >= ac["threshold"]).mean()), "n_rep": int(ac["n_rep"]),
                        "n_undefined": int(np.isnan(alphas).sum()),
                        "pi_g_unanimity": _g(am.pi_g(pi, eps, eps, "unanimity", rho)),
                    })
    return rows


def _true_pi_g(sc: dict) -> float:
    if sc.get("pool_size"):
        pe = pool_rates(sc["eps"], int(sc["pool_size"]))
        pb = pool_rates(sc["beta"], int(sc["pool_size"]))
        g1, g0 = am.pool_gammas(pe, pb)
        return sc["pi"] * g1 / (sc["pi"] * g1 + (1 - sc["pi"]) * g0)
    return am.pi_g(sc["pi"], sc["eps"], sc["beta"], "unanimity", sc.get("rho", 0.0))


def estimation_tables(cfg: dict, seed: int) -> tuple[list[dict], list[dict]]:
    ec = cfg["estimation"]
    summary, reps = [], []
    cache: dict[tuple, am.VoteFit] = {}
    for i, sc in enumerate(ec["scenarios"]):
        kw: dict = {"rho": sc.get("rho", 0.0)}
        if sc.get("pool_size"):
            kw = {"pool_eps": pool_rates(sc["eps"], int(sc["pool_size"])),
                  "pool_beta": pool_rates(sc["beta"], int(sc["pool_size"]))}
        truth = _true_pi_g(sc)
        for t, n in enumerate(ec["n_records"]):
            rng = np.random.default_rng([seed, 3, i, t])
            est = []
            for rep in range(int(ec["n_rep"])):
                votes, _ = am.simulate_votes(rng, int(n), sc["pi"], sc["eps"], sc["beta"], **kw)
                counts = am.vote_counts(votes.sum(axis=1))
                key = tuple(int(x) for x in counts)
                if key not in cache:
                    cache[key] = am.fit_votes(counts)
                fit = cache[key]
                est.append((fit.pi, fit.eps, fit.beta, fit.pi_g()))
                reps.append({"scenario": sc["name"], "n_records": int(n), "rep": rep,
                             "c0": key[0], "c1": key[1], "c2": key[2], "c3": key[3],
                             "pi_hat": _g(fit.pi), "eps_hat": _g(fit.eps), "beta_hat": _g(fit.beta),
                             "pi_g_hat": _g(fit.pi_g())})
            arr = np.array(est)
            row = {"scenario": sc["name"], "pi": sc["pi"], "eps": sc["eps"], "beta": sc["beta"],
                   "rho": sc.get("rho", 0.0), "pool_size": sc.get("pool_size", 0), "n_records": int(n),
                   "n_rep": int(ec["n_rep"]), "pi_g_true": _g(truth)}
            for col, name in enumerate(("pi_hat", "eps_hat", "beta_hat", "pi_g_hat")):
                q05, q50, q95 = np.quantile(arr[:, col], [0.05, 0.5, 0.95])
                row |= {f"{name}_q05": _g(q05), f"{name}_median": _g(q50), f"{name}_q95": _g(q95)}
            summary.append(row)
    return summary, reps


def run(cfg: dict, seed: int) -> list:
    """Пишет таблицы эксперимента и возвращает их пути."""
    paths = [write_csv(rules_table(cfg, seed), RESULTS_DIR / "filter_rules.csv"),
             write_csv(alpha_table(cfg, seed), RESULTS_DIR / "agreement_alpha.csv")]
    summary, reps = estimation_tables(cfg, seed)
    paths += [write_csv(summary, RESULTS_DIR / "estimation.csv"),
              write_csv(reps, RESULTS_DIR / "estimation_reps.csv")]
    return paths


def inputs(cfg: dict) -> Sequence:
    """Внешних входов нет: данные порождаются моделью по конфигурации и seed."""
    return []
