"""Pré-processamento sem vazamento e validação temporal.

- Split treino/teste por DATA (não aleatório): tudo antes de `inicio_teste` é treino.
- Purge: removemos do treino os últimos H pregões antes do teste, porque o alvo desses dias
  depende de preços que já estão no período de teste.
- Validação cruzada: `PurgedTimeSeriesSplit` — janelas expansivas sobre as DATAS únicas
  (todas as ações de um mesmo dia ficam sempre no mesmo fold) com intervalo (gap) de H pregões
  entre o fim do treino e o início da validação.
- Imputação, escalonamento e one-hot ficam dentro de um Pipeline/ColumnTransformer, então
  são ajustados somente nos dados de treino de cada fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.supervised.features import ATRIBUTOS_CAT, ATRIBUTOS_NUM


def split_temporal(base: pd.DataFrame, inicio_teste: str, horizonte: int):
    datas = np.sort(base["data"].unique())
    corte = np.searchsorted(datas, np.datetime64(inicio_teste))
    datas_treino = datas[: max(corte - horizonte, 0)]       # purge de H pregões
    treino = base[base["data"].isin(datas_treino)].reset_index(drop=True)
    teste = base[base["data"] >= np.datetime64(inicio_teste)].reset_index(drop=True)
    return treino, teste


class PurgedTimeSeriesSplit:
    """Validação cruzada temporal por datas, com gap entre treino e validação."""

    def __init__(self, n_splits: int = 5, gap: int = 5, min_treino_frac: float = 0.3):
        self.n_splits = n_splits
        self.gap = gap
        self.min_treino_frac = min_treino_frac

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("Passe groups=datas para o PurgedTimeSeriesSplit")
        datas = np.asarray(groups)
        unicas = np.sort(np.unique(datas))
        n = len(unicas)
        inicio_val = int(n * self.min_treino_frac)
        tam = (n - inicio_val) // self.n_splits
        for k in range(self.n_splits):
            a = inicio_val + k * tam
            b = a + tam if k < self.n_splits - 1 else n
            d_tr = unicas[: max(a - self.gap, 1)]
            d_va = unicas[a:b]
            yield np.where(np.isin(datas, d_tr))[0], np.where(np.isin(datas, d_va))[0]


def preprocessador(escalonar: bool = True) -> ColumnTransformer:
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler() if escalonar else "passthrough"),
    ])
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, ATRIBUTOS_NUM), ("cat", cat, ATRIBUTOS_CAT)])


class Subamostra(BaseEstimator, ClassifierMixin):
    """Treina o estimador interno em uma subamostra aleatória de no máximo `max_n` linhas.

    Usado no SVC: o custo do libsvm cresce ~ O(n^2)-O(n^3), inviável para dezenas de milhares
    de linhas numa grade com validação cruzada. A subamostra é sorteada só do treino do fold.
    """

    def __init__(self, estimator=None, max_n: int = 6000, random_state: int = 0):
        self.estimator = estimator
        self.max_n = max_n
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if len(y) > self.max_n:
            idx = np.random.default_rng(self.random_state).choice(len(y), self.max_n, replace=False)
            X, y = X[idx], y[idx]
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X))

    def decision_function(self, X):
        return self.estimator_.decision_function(np.asarray(X))
