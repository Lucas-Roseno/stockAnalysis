"""Instâncias do problema 38 (definidas ANTES dos experimentos).

1. `blobs_k3`   — instância controlada: 150 pontos 2D em 3 nuvens gaussianas bem separadas
                  (semente 2026). A partição correta é conhecida, o que permite validar o avaliador.
2. `b3_k4`, `b3_k6` — ações mais líquidas da B3 (mesmo COTAHIST da Parte 1), descritas por
                  6 atributos de risco/retorno calculados no período `inicio`..`fim`, padronizados (z-score):
                  retorno anualizado, volatilidade anualizada, beta vs. mercado (média igual das ações),
                  correlação com o mercado, máximo drawdown e log do volume financeiro médio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, PRICES_FILE
from src.optimization.problem import ClusteringProblem

ATRIBUTOS_B3 = ["ret_anual", "vol_anual", "beta", "corr_mercado", "max_drawdown", "log_volume"]


def blobs(seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centros = np.array([[0.0, 0.0], [5.0, 5.0], [0.0, 6.0]])
    X = np.vstack([rng.normal(c, 0.7, (50, 2)) for c in centros])
    y = np.repeat(np.arange(3), 50)
    return X, y


def atributos_b3(inicio: str = "2018-01-01", fim: str | None = None) -> pd.DataFrame:
    """`fim=None`: até o fim do penúltimo ano antes do último disponível (mesmo corte da Parte 1)."""
    p = pd.read_csv(PRICES_FILE, parse_dates=["data"])
    if fim is None:
        fim = f"{p['data'].max().year - 2}-12-31"
    p = p[(p["data"] >= inicio) & (p["data"] <= fim)]
    close = p.pivot(index="data", columns="ticker", values="fechamento_aj").sort_index()
    vol = p.pivot(index="data", columns="ticker", values="volume")
    r = np.log(close / close.shift(1)).iloc[1:]
    mkt = r.mean(axis=1)
    feats = pd.DataFrame(index=close.columns)
    feats["ret_anual"] = r.mean() * 252
    feats["vol_anual"] = r.std() * np.sqrt(252)
    feats["beta"] = r.apply(lambda s: s.cov(mkt) / mkt.var())
    feats["corr_mercado"] = r.apply(lambda s: s.corr(mkt))
    acum = close / close.cummax()
    feats["max_drawdown"] = acum.min() - 1
    feats["log_volume"] = np.log(vol.mean())
    feats = feats.dropna()
    feats.index.name = "ticker"
    return feats


def carregar(nome: str) -> ClusteringProblem:
    if nome == "blobs_k3":
        X, _ = blobs()
        return ClusteringProblem(X, 3, nome)
    if nome.startswith("b3_k"):
        k = int(nome.split("_k")[1])
        caminho = DATA_PROCESSED / "instancia_b3.csv"
        if not caminho.exists():
            atributos_b3().to_csv(caminho)
        feats = pd.read_csv(caminho, index_col="ticker")
        Z = (feats - feats.mean()) / feats.std(ddof=0)
        prob = ClusteringProblem(Z.values, k, nome)
        prob.tickers = feats.index.tolist()
        prob.atributos = feats
        return prob
    raise ValueError(nome)
