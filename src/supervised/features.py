"""Engenharia de atributos e variável-alvo para a Parte 1.

Tarefa: classificação binária — o preço de fechamento (ajustado) da ação daqui a H pregões
estará ACIMA do fechamento de hoje?  y = 1 se log(P_{t+H} / P_t) > 0, senão 0.

Todos os atributos do dia t usam apenas informação disponível até o fechamento de t
(janelas olhando para trás). Somente o alvo olha para frente.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ATRIBUTOS_NUM = [
    "ret_1", "ret_5", "ret_10", "ret_21",
    "vol_5", "vol_21", "rsi_14",
    "dist_sma_10", "dist_sma_21", "dist_sma_50",
    "amplitude", "log_vol_rel_21",
    "mkt_ret_1", "mkt_ret_5", "ret_rel_mkt_5",
]
ATRIBUTOS_CAT = ["ticker", "dia_semana"]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    ganho = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    perda = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = ganho / perda.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _por_ativo(g: pd.DataFrame, horizonte: int) -> pd.DataFrame:
    g = g.sort_values("data").copy()
    c = g["fechamento_aj"]
    lr = np.log(c / c.shift(1))
    out = pd.DataFrame({"data": g["data"].values, "ticker": g["ticker"].values}, index=g.index)
    out["ret_1"] = lr
    for n in (5, 10, 21):
        out[f"ret_{n}"] = np.log(c / c.shift(n))
    out["vol_5"] = lr.rolling(5).std()
    out["vol_21"] = lr.rolling(21).std()
    out["rsi_14"] = _rsi(c, 14)
    for n in (10, 21, 50):
        out[f"dist_sma_{n}"] = c / c.rolling(n).mean() - 1
    out["amplitude"] = (g["maxima"] - g["minima"]) / g["fechamento"]
    out["log_vol_rel_21"] = np.log(g["volume"] / g["volume"].rolling(21).mean())
    out["ret_fut"] = np.log(c.shift(-horizonte) / c)
    return out


def montar_base(precos: pd.DataFrame, n_ativos: int = 20, horizonte: int = 5) -> pd.DataFrame:
    """Gera o painel (data, ticker) -> atributos + alvo para os `n_ativos` mais líquidos."""
    p = precos[precos["rank_liquidez"] <= n_ativos]
    base = pd.concat([_por_ativo(g, horizonte) for _, g in p.groupby("ticker")])

    # Fator de mercado: média igualmente ponderada dos retornos do universo no dia
    mkt = base.groupby("data")["ret_1"].mean().rename("mkt_ret_1").to_frame()
    mkt["mkt_ret_5"] = mkt["mkt_ret_1"].rolling(5).sum()
    base = base.merge(mkt, left_on="data", right_index=True, how="left")
    base["ret_rel_mkt_5"] = base["ret_5"] - base["mkt_ret_5"]
    base["dia_semana"] = base["data"].dt.dayofweek.astype(str)

    base["alvo"] = (base["ret_fut"] > 0).astype(int)
    base = base.dropna(subset=["ret_fut"])           # últimos H dias de cada ativo não têm alvo
    base = base.dropna(subset=["dist_sma_50"])       # aquecimento das janelas (50 pregões)
    base = base.replace([np.inf, -np.inf], np.nan)
    return base.sort_values(["data", "ticker"]).reset_index(drop=True)
