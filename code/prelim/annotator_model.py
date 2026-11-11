r"""Модель меток статичности трёх аннотаторов: фильтр включения, согласие и оценка параметров по голосам.

Обозначения статьи (раздел «Решение», предложения 2 и 3). Метка аннотатора $z_r(q) = 1$ — «вопрос статичен».
Доля нестатических вопросов среди черновиков — $\pi$; нестатический вопрос аннотатор ошибочно признаёт
статическим с вероятностью $\varepsilon$, статический ошибочно отвергает с вероятностью $\beta$.
Число голосов «статичен» $k(q) = \sum_{r=1}^{R} z_r(q)$.

Правила включения в $G^+$ по метке статичности (остальные условия включения не зависят от статичности):

* ``one`` — один аннотатор, $R = 1$, включение при $z = 1$;
* ``majority`` — большинство, $R = 3$, включение при $k \ge 2$;
* ``unanimity`` — единогласие, $R = 3$, включение при $k = 3$ (ADR-027).

Вероятности пройти фильтр: $\gamma_1$ — для нестатического вопроса, $\gamma_0$ — для статического;
доля нестатических вопросов в $G^+$ по формуле Байеса $\pi_G = \pi\gamma_1 / (\pi\gamma_1 + (1-\pi)\gamma_0)$.

Коррелированные ошибки: вероятность ошибки на вопросе $e_q$ случайна, $e_q \sim \mathrm{Beta}$ со средним
$\varepsilon$ (или $\beta$) и внутриклассовой корреляцией $\eta$; при данном $e_q$ метки независимы, так что
$k$ имеет бета-биномиальное распределение. При $\eta = 0$ ошибки независимы и $k$ биномиально.

Все функции чистые: числа на входе — числа на выходе; случайность только в ``simulate_votes`` через
переданный генератор ``numpy.random.Generator``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Sequence

import numpy as np

RULES: dict[str, tuple[int, int]] = {
    "one": (1, 1),        # (R, наименьшее число голосов «статичен» для включения)
    "majority": (3, 2),
    "unanimity": (3, 3),
}


# --- Распределение числа голосов ---------------------------------------------------------------

_COEF: dict[int, np.ndarray] = {}


def _binom_coef(R: int) -> np.ndarray:
    if R not in _COEF:
        _COEF[R] = np.array([comb(R, j) for j in range(R + 1)], dtype=float)
    return _COEF[R]


def _beta_params(mean: float, rho: float) -> tuple[float, float]:
    """Параметры бета-распределения со средним ``mean`` и внутриклассовой корреляцией ``rho`` ∈ (0, 1)."""
    s = (1.0 - rho) / rho
    return mean * s, (1.0 - mean) * s


def count_pmf(p: float, R: int, rho: float = 0.0) -> np.ndarray:
    r"""Распределение числа «успехов» $k = 0, \dots, R$ из $R$ меток с вероятностью успеха $p$.

    При ``rho = 0`` — биномиальное $\binom{R}{k} p^k (1-p)^{R-k}$, иначе — бета-биномиальное с той же
    средней вероятностью $p$ и внутриклассовой корреляцией ``rho`` (вероятность успеха на вопросе
    $p_q \sim \mathrm{Beta}$, $\mathbb{E} p_q = p$).
    """
    k = np.arange(R + 1)
    if rho == 0.0 or p in (0.0, 1.0):
        return _binom_coef(R) * p**k * (1 - p) ** (R - k)
    from scipy.stats import betabinom

    a, b = _beta_params(p, rho)
    return betabinom.pmf(k, R, a, b)


def vote_pmf(pi: float, eps: float, beta: float, R: int = 3, rho: float = 0.0) -> np.ndarray:
    r"""$P(k) = \pi\,P(k \mid \text{нестатический}) + (1-\pi)\,P(k \mid \text{статический})$, $k = 0, \dots, R$.

    Для нестатического вопроса голос «статичен» — ошибка (вероятность $\varepsilon$), для статического —
    верная метка (вероятность $1 - \beta$).
    """
    return pi * count_pmf(eps, R, rho) + (1 - pi) * count_pmf(1 - beta, R, rho)


# --- Фильтр включения (предложение 2) ----------------------------------------------------------

def gammas(eps: float, beta: float, rule: str = "unanimity", rho: float = 0.0) -> tuple[float, float]:
    r"""$(\gamma_1, \gamma_0)$ — вероятности пройти фильтр для нестатического и статического вопроса."""
    R, m = RULES[rule]
    g1 = float(count_pmf(eps, R, rho)[m:].sum())
    g0 = float(count_pmf(1 - beta, R, rho)[m:].sum())
    return g1, g0


def pi_g(pi: float, eps: float, beta: float, rule: str = "unanimity", rho: float = 0.0) -> float:
    r"""Ожидаемая доля нестатических вопросов в $G^+$: $\pi_G = \pi\gamma_1 / (\pi\gamma_1 + (1-\pi)\gamma_0)$."""
    g1, g0 = gammas(eps, beta, rule, rho)
    return pi * g1 / (pi * g1 + (1 - pi) * g0)


def pool_gammas(pool_eps: Sequence[float], pool_beta: Sequence[float], rule: str = "unanimity") -> tuple[float, float]:
    r"""$(\gamma_1, \gamma_0)$ для пула с индивидуальными $\varepsilon_r$, $\beta_r$: среднее по всем тройкам различных аннотаторов.

    Записи раздаются равновероятно (ADR-028), поэтому вероятность пройти фильтр — среднее по
    $\binom{|\text{пул}|}{R}$ тройкам; внутри тройки ошибки независимы.
    """
    from itertools import combinations

    R, m = RULES[rule]
    pe = np.asarray(pool_eps, dtype=float)
    pb = np.asarray(pool_beta, dtype=float)

    def passes(ps: np.ndarray) -> float:
        dist = np.array([1.0])  # распределение числа голосов «статичен» (пуассон-биномиальное)
        for p in ps:
            dist = np.convolve(dist, [1 - p, p])
        return float(dist[m:].sum())

    triples = list(combinations(range(pe.size), R))
    g1 = float(np.mean([passes(pe[list(t)]) for t in triples]))
    g0 = float(np.mean([passes(1 - pb[list(t)]) for t in triples]))
    return g1, g0


def pi_g_bound(pi: float, eps: float, beta: float, rule: str = "unanimity") -> float:
    r"""Верхняя граница предложения 2 при независимых ошибках: $\pi_G \le \pi\gamma_1 / ((1-\pi)\gamma_0)$.

    Для единогласия $\gamma_1 \le \varepsilon^3$, $\gamma_0 \ge (1-\beta)^3$, откуда
    $\pi_G \le \pi\varepsilon^3 / ((1-\pi)(1-\beta)^3)$.
    """
    g1, g0 = gammas(eps, beta, rule)
    return pi * g1 / ((1 - pi) * g0)


# --- Согласие аннотаторов ----------------------------------------------------------------------

def expected_alpha(pi: float, eps: float, beta: float, rho: float = 0.0) -> float:
    r"""Предел $\alpha$ Криппендорфа (номинальная шкала, две категории) при числе записей $n \to \infty$.

    $\alpha = 1 - D_o / D_e$, где $D_o$ — вероятность, что два аннотатора одной записи разошлись,
    $D_e = 2p(1-p)$ — та же вероятность для двух случайных меток, $p = \pi\varepsilon + (1-\pi)(1-\beta)$ —
    доля голосов «статичен». При вероятности ошибки на вопросе $e_q$:
    $\mathbb{P}(\text{расхождение}) = 2\,\mathbb{E}[e_q(1-e_q)] = 2(e - e^2 - \eta e(1-e))$.
    """
    def disagree(e: float) -> float:
        return 2 * (e - e * e - rho * e * (1 - e))

    d_o = pi * disagree(eps) + (1 - pi) * disagree(beta)
    p = pi * eps + (1 - pi) * (1 - beta)
    d_e = 2 * p * (1 - p)
    return 1.0 - d_o / d_e if d_e > 0 else float("nan")


# --- Оценка параметров по числу голосов (предложение 3) ----------------------------------------

@dataclass(frozen=True)
class VoteFit:
    pi: float
    eps: float
    beta: float
    loglik: float
    iterations: int

    def pi_g(self, rule: str = "unanimity") -> float:
        return pi_g(self.pi, self.eps, self.beta, rule)


def vote_counts(k: Sequence[int], R: int = 3) -> np.ndarray:
    """Частоты числа голосов «статичен» $c_k$, $k = 0, \\dots, R$ — достаточная статистика модели."""
    return np.bincount(np.asarray(k, dtype=int), minlength=R + 1).astype(float)


def _loglik(c: np.ndarray, pi: float, eps: float, theta: float, R: int) -> float:
    p = pi * count_pmf(eps, R) + (1 - pi) * count_pmf(theta, R)
    mask = c > 0
    return float((c[mask] * np.log(np.clip(p[mask], 1e-300, None))).sum())


def fit_votes(counts: Sequence[float], R: int = 3, tol: float = 1e-12, max_iter: int = 20000) -> VoteFit:
    r"""Оценка максимального правдоподобия $(\pi, \varepsilon, \beta)$ по частотам $c_k$ EM-алгоритмом.

    Смесь двух биномиальных распределений $\mathrm{Bin}(R, \varepsilon)$ и $\mathrm{Bin}(R, \theta)$,
    $\theta = 1 - \beta$; E-шаг — апостериорная вероятность нестатичности записи с $k$ голосами, M-шаг —
    взвешенные доли. Несколько стартовых точек, выбирается наибольшее правдоподобие; метки компонент
    фиксируются условием $\varepsilon < \theta$ (аннотаторы лучше случайного: $\varepsilon + \beta < 1$).
    """
    c = np.asarray(counts, dtype=float)
    k = np.arange(R + 1)
    n = c.sum()
    best: VoteFit | None = None
    for pi0 in (0.05, 0.2, 0.5):
        for eps0 in (0.05, 0.2):
            for th0 in (0.8, 0.95):
                pi, eps, th = pi0, eps0, th0
                ll_old = -np.inf
                it = 0
                for it in range(1, max_iter + 1):
                    a = pi * count_pmf(eps, R)
                    b = (1 - pi) * count_pmf(th, R)
                    r = np.divide(a, a + b, out=np.zeros_like(a), where=(a + b) > 0)
                    w1 = (c * r).sum()
                    w0 = n - w1
                    pi = w1 / n
                    eps = (c * r * k).sum() / (R * w1) if w1 > 0 else eps
                    th = (c * (1 - r) * k).sum() / (R * w0) if w0 > 0 else th
                    ll = _loglik(c, pi, eps, th, R)
                    if abs(ll - ll_old) < tol:
                        break
                    ll_old = ll
                if eps > th:  # фиксация меток компонент
                    pi, eps, th = 1 - pi, th, eps
                fit = VoteFit(float(pi), float(eps), float(1 - th), _loglik(c, pi, eps, th, R), it)
                if best is None or fit.loglik > best.loglik + 1e-9:
                    best = fit
    assert best is not None
    return best


def moments_estimate(pmf: Sequence[float], R: int = 3) -> tuple[float, float, float]:
    r"""Конструктивное доказательство идентифицируемости: $(\pi, \varepsilon, \beta)$ по распределению $P(k)$.

    Факториальные моменты $\mathbb{E}[k^{\underline{j}}] = R^{\underline{j}} m_j$, $m_j = \pi\varepsilon^j + (1-\pi)\theta^j$,
    $j = 1, 2, 3$ — моменты двухточечного распределения на $\{\varepsilon, \theta\}$ с весами $\pi, 1-\pi$.
    Атомы — корни $x^2 + a x + b$, где $(b, a)$ решают систему Ганкеля
    $\begin{pmatrix}1 & m_1\\ m_1 & m_2\end{pmatrix}\binom{b}{a} = -\binom{m_2}{m_3}$ с определителем
    $\pi(1-\pi)(\theta-\varepsilon)^2 > 0$; затем $\pi = (\theta - m_1) / (\theta - \varepsilon)$.
    """
    p = np.asarray(pmf, dtype=float)
    p = p / p.sum()
    k = np.arange(R + 1, dtype=float)
    falling = [k, k * (k - 1), k * (k - 1) * (k - 2)]
    denom = [R, R * (R - 1), R * (R - 1) * (R - 2)]
    m1, m2, m3 = ((p * f).sum() / d for f, d in zip(falling, denom))
    b, a = np.linalg.solve(np.array([[1.0, m1], [m1, m2]]), -np.array([m2, m3]))
    roots = np.sort(np.roots([1.0, a, b]).real)
    eps, theta = float(roots[0]), float(roots[1])
    pi = (theta - m1) / (theta - eps)
    return float(pi), eps, float(1 - theta)


# --- Порождение синтетических меток ------------------------------------------------------------

def simulate_votes(
    rng: np.random.Generator,
    n: int,
    pi: float,
    eps: float,
    beta: float,
    R: int = 3,
    rho: float = 0.0,
    pool_eps: Sequence[float] | None = None,
    pool_beta: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Метки $z_r(q)$ для $n$ записей: матрица $n \times R$ из 0/1 и вектор истинной нестатичности.

    Без пула все аннотаторы одинаковы ($\varepsilon$, $\beta$, корреляция ``rho``). С пулом каждой записи
    достаётся тройка различных аннотаторов, выбранная равновероятно (ADR-028: записи раздаёт Argilla),
    у аннотатора $r$ свои $\varepsilon_r$, $\beta_r$; ошибки независимы.
    """
    nonstatic = rng.random(n) < pi
    if pool_eps is None:
        if rho == 0.0:
            err = np.where(nonstatic, eps, beta)[:, None]
        else:
            a1, b1 = _beta_params(eps, rho)
            a0, b0 = _beta_params(beta, rho)
            err = np.where(nonstatic, rng.beta(a1, b1, n), rng.beta(a0, b0, n))[:, None]
        wrong = rng.random((n, R)) < err
    else:
        pe = np.asarray(pool_eps, dtype=float)
        pb = np.asarray(pool_beta if pool_beta is not None else pool_eps, dtype=float)
        idx = np.argsort(rng.random((n, pe.size)), axis=1)[:, :R]
        err = np.where(nonstatic[:, None], pe[idx], pb[idx])
        wrong = rng.random((n, R)) < err
    # голос «статичен»: у статического — верная метка, у нестатического — ошибка
    static_vote = np.where(nonstatic[:, None], wrong, ~wrong)
    return static_vote.astype(np.int8), nonstatic
