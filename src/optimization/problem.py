"""Problema 38 — Clustering guiado por metaheurísticas.

Formulação (comum a AG, PSO e CLONALG):
  Dados: X ∈ R^{n×d} (n objetos, d atributos padronizados) e o número de grupos k.
  Variáveis de decisão: centroides C = (c_1, ..., c_k), c_j ∈ R^d.
  Representação: vetor real x ∈ R^{k·d} (centroides concatenados), limitado por caixa:
      min(X[:, a]) <= c_j[a] <= max(X[:, a]) para todo atributo a.
  Decodificação: cada objeto i é atribuído ao centroide mais próximo (distância euclidiana).
  Objetivo (minimizar): SSE(C) = Σ_i ||x_i − c_{g(i)}||²   (dispersão intracluster).
  Restrição de viabilidade: todos os k grupos têm pelo menos 1 objeto (nenhum cluster vazio).
  Reparo: enquanto houver grupo vazio, seu centroide é movido para o objeto mais distante
      do próprio centroide (dentre grupos com >1 objeto). Isso sempre gera solução viável
      se n >= k e há >= k pontos distintos, e não piora o SSE (o ponto passa a ter distância 0).

Custo de avaliação: cada chamada a `evaluate` conta 1 avaliação da função objetivo.
O reparo usa as mesmas distâncias, mas não é contado como avaliação — ele é igual para os três
métodos e seu custo aparece no tempo de execução.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Avaliacao:
    sse: float
    viavel: bool
    n_vazios: int
    rotulos: np.ndarray


class ClusteringProblem:
    def __init__(self, X: np.ndarray, k: int, nome: str = "instancia"):
        X = np.asarray(X, dtype=float)
        if len(np.unique(X, axis=0)) < k:
            raise ValueError("A instância precisa de pelo menos k pontos distintos")
        self.X = X
        self.k = k
        self.n, self.d = X.shape
        self.dim = k * self.d
        self.nome = nome
        self.lo = np.tile(X.min(axis=0), k)
        self.hi = np.tile(X.max(axis=0), k)
        self.amplitude = self.hi - self.lo
        self.n_evals = 0

    # ---------- decodificação ----------
    def decode(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(x, float), self.lo, self.hi).reshape(self.k, self.d)

    def _distancias(self, C: np.ndarray) -> np.ndarray:
        # ||x - c||² = ||x||² - 2 x·c + ||c||²   -> matriz n×k
        d2 = (self.X ** 2).sum(1)[:, None] - 2 * self.X @ C.T + (C ** 2).sum(1)[None, :]
        return np.maximum(d2, 0.0)

    def atribuir(self, C: np.ndarray):
        d2 = self._distancias(C)
        rot = d2.argmin(axis=1)
        return rot, d2[np.arange(self.n), rot]

    # ---------- avaliação (conta orçamento) ----------
    def evaluate(self, x: np.ndarray) -> Avaliacao:
        self.n_evals += 1
        C = self.decode(x)
        rot, dmin = self.atribuir(C)
        tamanhos = np.bincount(rot, minlength=self.k)
        n_vazios = int((tamanhos == 0).sum())
        return Avaliacao(float(dmin.sum()), n_vazios == 0, n_vazios, rot)

    # ---------- reparo ----------
    def repair(self, x: np.ndarray) -> np.ndarray:
        C = self.decode(x).copy()
        for _ in range(self.k):
            rot, dmin = self.atribuir(C)
            tamanhos = np.bincount(rot, minlength=self.k)
            vazios = np.where(tamanhos == 0)[0]
            if len(vazios) == 0:
                break
            candidatos = np.where(tamanhos[rot] > 1)[0]
            p = candidatos[np.argmax(dmin[candidatos])]
            C[vazios[0]] = self.X[p]
        return C.ravel()

    # ---------- utilidades ----------
    def solucao_aleatoria(self, rng: np.random.Generator) -> np.ndarray:
        """k objetos distintos sorteados como centroides (sempre viável após reparo)."""
        idx = rng.choice(self.n, self.k, replace=False)
        return self.repair(self.X[idx].ravel())

    def alinhar(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Reordena os centroides de x para casar com os de ref (algoritmo húngaro).

        O SSE não depende da ordem dos centroides (simetria de rótulos); alinhar antes de
        recombinar/mover evita misturar o centroide j de uma solução com um grupo diferente
        de outra solução.
        """
        from scipy.optimize import linear_sum_assignment
        A = x.reshape(self.k, self.d)
        B = ref.reshape(self.k, self.d)
        custo = ((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)
        _, col = linear_sum_assignment(custo)
        return A[col].ravel()


class Orcamento:
    """Controla o orçamento de avaliações e registra a convergência (melhor SSE vs. avaliações)."""

    def __init__(self, problema: ClusteringProblem, max_evals: int):
        self.p = problema
        self.max_evals = max_evals
        self.inicio = problema.n_evals
        self.melhor_sse = np.inf
        self.melhor_x = None
        self.melhor_viavel = False
        self.hist_evals: list[int] = []
        self.hist_sse: list[float] = []

    @property
    def usados(self) -> int:
        return self.p.n_evals - self.inicio

    @property
    def esgotado(self) -> bool:
        return self.usados >= self.max_evals

    def avaliar(self, x: np.ndarray) -> float:
        av = self.p.evaluate(x)
        if av.viavel and av.sse < self.melhor_sse:
            self.melhor_sse, self.melhor_x, self.melhor_viavel = av.sse, np.array(x, copy=True), True
            self.hist_evals.append(self.usados)
            self.hist_sse.append(av.sse)
        return av.sse if av.viavel else av.sse + 1e9 * av.n_vazios  # não deve ocorrer: tudo é reparado

    def resultado(self, **extra) -> dict:
        return {
            "melhor_sse": self.melhor_sse, "melhor_x": self.melhor_x, "viavel": self.melhor_viavel,
            "avaliacoes": self.usados, "hist_evals": np.array(self.hist_evals),
            "hist_sse": np.array(self.hist_sse), **extra,
        }
