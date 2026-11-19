"""PSO contínuo de centroides (implementação própria) para o problema 38.

Justificativa: a representação comum é contínua (centroides em R^{k·d}), então o PSO
contínuo clássico se aplica diretamente, sem discretização.

Posição x_i: centroides concatenados. Velocidade v_i: mesmo tamanho.
Atualização (gbest, inércia decrescente):
    v ← w·v + c1·r1·(pbest_i − x) + c2·r2·(gbest − x)
    x ← x + v
  w decresce linearmente de `w_max` a `w_min` conforme o orçamento é consumido;
  |v| é limitada a `vmax`·amplitude do atributo.
Limites: posição projetada na caixa [min(X), max(X)] por atributo; a componente da velocidade
  que empurrava para fora é zerada.
Simetria de rótulos: antes de cada atualização, os centroides de x_i, v_i e pbest_i são
  reordenados para casar com os do gbest (algoritmo húngaro). Sem isso, a atração social pode
  puxar o centroide j da partícula para o centroide de OUTRO grupo do gbest.
Viabilidade: após mover, grupos vazios são reparados (problem.repair).
Parada: orçamento de avaliações esgotado.
"""
from __future__ import annotations

import time

import numpy as np

from src.optimization.problem import ClusteringProblem, Orcamento

PADRAO = dict(enxame=30, w_max=0.9, w_min=0.4, c1=1.5, c2=1.5, vmax=0.2, alinhar=True)


def run(problema: ClusteringProblem, max_evals: int, seed: int, **params) -> dict:
    cfg = {**PADRAO, **params}
    rng = np.random.default_rng(seed)
    orc = Orcamento(problema, max_evals)
    t0 = time.perf_counter()
    k, d = problema.k, problema.d
    vlim = cfg["vmax"] * problema.amplitude

    x = np.array([problema.solucao_aleatoria(rng) for _ in range(cfg["enxame"])])
    v = np.zeros_like(x)
    f = np.array([orc.avaliar(xi) for xi in x])
    pbest, pbest_f = x.copy(), f.copy()
    g = int(np.argmin(pbest_f))
    gbest, gbest_f = pbest[g].copy(), pbest_f[g]

    def _perm(vet, perm):
        return vet.reshape(k, d)[perm].ravel()

    while not orc.esgotado:
        w = cfg["w_max"] - (cfg["w_max"] - cfg["w_min"]) * orc.usados / max_evals
        for i in range(cfg["enxame"]):
            if orc.esgotado:
                break
            if cfg["alinhar"]:
                from scipy.optimize import linear_sum_assignment
                A, B = x[i].reshape(k, d), gbest.reshape(k, d)
                _, perm = linear_sum_assignment(((B[:, None] - A[None]) ** 2).sum(-1))
                x[i], v[i] = _perm(x[i], perm), _perm(v[i], perm)
                pbest[i] = problema.alinhar(pbest[i], gbest)
            r1, r2 = rng.random(problema.dim), rng.random(problema.dim)
            v[i] = w * v[i] + cfg["c1"] * r1 * (pbest[i] - x[i]) + cfg["c2"] * r2 * (gbest - x[i])
            v[i] = np.clip(v[i], -vlim, vlim)
            novo = x[i] + v[i]
            fora = (novo < problema.lo) | (novo > problema.hi)
            v[i][fora] = 0.0
            x[i] = problema.repair(np.clip(novo, problema.lo, problema.hi))
            fi = orc.avaliar(x[i])
            if fi < pbest_f[i]:
                pbest[i], pbest_f[i] = x[i].copy(), fi
                if fi < gbest_f:
                    gbest, gbest_f = x[i].copy(), fi

    return orc.resultado(tempo_s=time.perf_counter() - t0, algoritmo="PSO", params=cfg)
