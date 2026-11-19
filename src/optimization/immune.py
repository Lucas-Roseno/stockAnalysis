"""CLONALG (seleção clonal, implementação própria) para o problema 38.

Anticorpo: vetor de centroides (mesma representação comum).
Afinidade: transformação monotônica do custo, normalizada na população:
    a_i = (SSE_max − SSE_i) / (SSE_max − SSE_min) ∈ [0, 1]   (1 = melhor).
    Os resultados são sempre reportados em SSE (mesma escala dos outros métodos).
Seleção: os `n_sel` anticorpos de maior afinidade.
Clonagem: o anticorpo de posição r (1 = melhor) gera round(beta·N / r) clones.
Hipermutação (inversamente proporcional à afinidade): taxa α = exp(−rho·a_i).
    (i) perturbação gaussiana de todos os genes com desvio α·sigma·amplitude;
    (ii) com probabilidade α, "reatribuição": um centroide sorteado salta para um objeto
        aleatório (perturbar centroides ou reatribuir cluster, conforme o Apêndice A).
    Clones são reparados (sem grupos vazios) antes de avaliar.
Atualização: cada anticorpo selecionado é substituído pelo seu melhor clone, se este for melhor.
Edição de receptores: os `d_novos` piores anticorpos são trocados por novos aleatórios.
Parada: orçamento de avaliações esgotado.
"""
from __future__ import annotations

import time

import numpy as np

from src.optimization.problem import ClusteringProblem, Orcamento

PADRAO = dict(pop=20, n_sel=10, beta=1.0, rho=3.0, sigma=0.1, d_novos=2)


def run(problema: ClusteringProblem, max_evals: int, seed: int, **params) -> dict:
    cfg = {**PADRAO, **params}
    rng = np.random.default_rng(seed)
    orc = Orcamento(problema, max_evals)
    t0 = time.perf_counter()
    k, d = problema.k, problema.d

    ab = np.array([problema.solucao_aleatoria(rng) for _ in range(cfg["pop"])])
    f = np.array([orc.avaliar(x) for x in ab])

    while not orc.esgotado:
        ordem = np.argsort(f)
        ab, f = ab[ordem], f[ordem]
        fmin, fmax = f[0], f[-1]
        afin = (fmax - f) / (fmax - fmin) if fmax > fmin else np.ones_like(f)

        for r in range(cfg["n_sel"]):
            if orc.esgotado:
                break
            n_clones = max(1, int(round(cfg["beta"] * cfg["pop"] / (r + 1))))
            alfa = np.exp(-cfg["rho"] * afin[r])
            melhor_c, melhor_fc = None, np.inf
            for _ in range(n_clones):
                if orc.esgotado:
                    break
                c = ab[r] + rng.normal(0, 1, problema.dim) * alfa * cfg["sigma"] * problema.amplitude
                if rng.random() < alfa:
                    c.reshape(k, d)[rng.integers(k)] = problema.X[rng.integers(problema.n)]
                c = problema.repair(c)
                fc = orc.avaliar(c)
                if fc < melhor_fc:
                    melhor_c, melhor_fc = c, fc
            if melhor_c is not None and melhor_fc < f[r]:
                ab[r], f[r] = melhor_c, melhor_fc

        # edição de receptores: substitui os piores por anticorpos novos
        piores = np.argsort(f)[-cfg["d_novos"]:]
        for i in piores:
            if orc.esgotado:
                break
            ab[i] = problema.solucao_aleatoria(rng)
            f[i] = orc.avaliar(ab[i])

    return orc.resultado(tempo_s=time.perf_counter() - t0, algoritmo="CLONALG", params=cfg)
