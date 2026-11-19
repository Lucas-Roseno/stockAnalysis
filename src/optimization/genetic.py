"""Algoritmo Genético (implementação própria) para o problema 38.

Codificação: vetor real de k·d genes (centroides concatenados).
Inicialização: cada indivíduo = k objetos distintos sorteados como centroides.
Seleção: torneio de tamanho `torneio`.
Cruzamento (prob. `pc`): os centroides do pai 2 são primeiro ALINHADOS aos do pai 1
    (algoritmo húngaro, ver ClusteringProblem.alinhar); depois cada centroide do filho
    vem inteiro do pai 1 ou do pai 2 (uniforme por centroide) e é misturado
    aritmeticamente com fator aleatório λ ∈ [0, 1] (BLX-0 por centroide).
Mutação: (i) gaussiana por gene com prob. `pm` e desvio `sigma`·amplitude do atributo;
    (ii) com prob. `p_reinicio`, um centroide sorteado salta para um objeto aleatório
    (operador específico do domínio: ajuda a escapar de grupos mal posicionados).
Reparo: grupos vazios são reparados (ver problem.py) antes da avaliação.
Substituição: geracional com elitismo (`elite` melhores passam direto).
Parada: orçamento de avaliações esgotado.
"""
from __future__ import annotations

import time

import numpy as np

from src.optimization.problem import ClusteringProblem, Orcamento

PADRAO = dict(pop=50, torneio=3, pc=0.9, pm=None, sigma=0.05, p_reinicio=0.1, elite=2)


def run(problema: ClusteringProblem, max_evals: int, seed: int, **params) -> dict:
    cfg = {**PADRAO, **params}
    rng = np.random.default_rng(seed)
    orc = Orcamento(problema, max_evals)
    t0 = time.perf_counter()
    pm = cfg["pm"] if cfg["pm"] is not None else 1.0 / problema.dim
    k, d = problema.k, problema.d

    pop = np.array([problema.solucao_aleatoria(rng) for _ in range(cfg["pop"])])
    fit = np.array([orc.avaliar(x) for x in pop])

    def torneio():
        idx = rng.choice(len(pop), cfg["torneio"], replace=False)
        return pop[idx[np.argmin(fit[idx])]]

    while not orc.esgotado:
        ordem = np.argsort(fit)
        nova = [pop[i].copy() for i in ordem[: cfg["elite"]]]
        nova_fit = [fit[i] for i in ordem[: cfg["elite"]]]
        while len(nova) < cfg["pop"] and not orc.esgotado:
            p1, p2 = torneio(), torneio()
            if rng.random() < cfg["pc"]:
                p2 = problema.alinhar(p2, p1)
                A, B = p1.reshape(k, d), p2.reshape(k, d)
                mascara = rng.random(k) < 0.5
                lam = rng.random((k, 1))
                filho = np.where(mascara[:, None], lam * A + (1 - lam) * B, lam * B + (1 - lam) * A).ravel()
            else:
                filho = p1.copy()
            genes = rng.random(problema.dim) < pm
            filho[genes] += rng.normal(0, cfg["sigma"], genes.sum()) * problema.amplitude[genes]
            if rng.random() < cfg["p_reinicio"]:
                j = rng.integers(k)
                filho.reshape(k, d)[j] = problema.X[rng.integers(problema.n)]
            filho = problema.repair(filho)
            nova.append(filho)
            nova_fit.append(orc.avaliar(filho))
        pop, fit = np.array(nova), np.array(nova_fit)

    return orc.resultado(tempo_s=time.perf_counter() - t0, algoritmo="AG", params=cfg)
