"""Referências simples para contextualizar a qualidade (não substituem os três métodos):

* `busca_aleatoria`: sorteia soluções viáveis aleatórias (k objetos como centroides) com o
  MESMO orçamento de avaliações e guarda a melhor.
* `kmeans`: algoritmo de Lloyd com inicialização k-means++ (implementado aqui em NumPy),
  repetido `reinicios` vezes. É a heurística clássica para o mesmo SSE e serve como
  "melhor resultado conhecido" aproximado.
"""
from __future__ import annotations

import time

import numpy as np

from src.optimization.problem import ClusteringProblem, Orcamento


def busca_aleatoria(problema: ClusteringProblem, max_evals: int, seed: int, **_) -> dict:
    rng = np.random.default_rng(seed)
    orc = Orcamento(problema, max_evals)
    t0 = time.perf_counter()
    while not orc.esgotado:
        orc.avaliar(problema.solucao_aleatoria(rng))
    return orc.resultado(tempo_s=time.perf_counter() - t0, algoritmo="Aleatória", params={})


def _kmeanspp(X, k, rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = ((X[:, None] - np.array(C)[None]) ** 2).sum(-1).min(1)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(C)


def kmeans(problema: ClusteringProblem, seed: int, reinicios: int = 50, max_iter: int = 300) -> dict:
    rng = np.random.default_rng(seed)
    X, k = problema.X, problema.k
    melhor = (np.inf, None)
    t0 = time.perf_counter()
    for _ in range(reinicios):
        C = _kmeanspp(X, k, rng)
        for _ in range(max_iter):
            rot, _ = problema.atribuir(C)
            novo = np.array([X[rot == j].mean(0) if (rot == j).any() else C[j] for j in range(k)])
            if np.allclose(novo, C):
                break
            C = novo
        av = problema.evaluate(problema.repair(C.ravel()))
        if av.viavel and av.sse < melhor[0]:
            melhor = (av.sse, problema.repair(C.ravel()))
    return {"melhor_sse": melhor[0], "melhor_x": melhor[1], "tempo_s": time.perf_counter() - t0}
