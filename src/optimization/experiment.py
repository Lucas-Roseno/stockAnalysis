"""Parte 2 — experimento comparativo AG × PSO × CLONALG no problema 38.

Protocolo (definido antes de olhar resultados):
  * instâncias: blobs_k3, b3_k4, b3_k6 (ver instances.py);
  * orçamento: MAX_EVALS avaliações da função objetivo por execução, para todos os métodos
    (inclui avaliações da população inicial, filhos, partículas, clones e anticorpos novos);
  * SEMENTES fixas — uma execução independente por semente, por algoritmo e instância;
  * referências: busca aleatória (mesmo orçamento) e k-means++ com 50 reinícios.

Uso:
    python -m src.optimization.experiment                    # completo
    python -m src.optimization.experiment --execucoes 3 --max-evals 2000   # rápido
"""
from __future__ import annotations

import argparse
import json
import platform

import numpy as np
import pandas as pd

from src.config import FIGURES, PRICES_FILE, TABLES
from src.optimization import genetic, immune, reference, swarm
from src.optimization.instances import ATRIBUTOS_B3, carregar
from src.plotstyle import PALETA, plt

MAX_EVALS = 10_000
SEMENTES = list(range(101, 131))  # 30 disponíveis; por padrão usa as 10 primeiras
ALGORITMOS = {"AG": genetic.run, "PSO": swarm.run, "CLONALG": immune.run, "Aleatória": reference.busca_aleatoria}
COR = {"AG": PALETA[0], "PSO": PALETA[1], "CLONALG": PALETA[2], "Aleatória": "#8a8984"}


def curva_mediana(execs, grade):
    """Melhor SSE até cada ponto da grade de avaliações (função degrau), por execução."""
    m = np.full((len(execs), len(grade)), np.nan)
    for i, r in enumerate(execs):
        idx = np.searchsorted(r["hist_evals"], grade, side="right") - 1
        ok = idx >= 0
        m[i, ok] = r["hist_sse"][idx[ok]]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instancias", nargs="*", default=["blobs_k3", "b3_k4", "b3_k6"])
    ap.add_argument("--execucoes", type=int, default=10)
    ap.add_argument("--max-evals", type=int, default=MAX_EVALS)
    args = ap.parse_args()
    sementes = SEMENTES[: args.execucoes]

    instancias = [i for i in args.instancias if not (i.startswith("b3") and not PRICES_FILE.exists())]
    linhas, resumo, ref_linhas = [], [], []
    for nome in instancias:
        prob = carregar(nome)
        km = reference.kmeans(prob, seed=0)
        ref_linhas.append({"instancia": nome, "n": prob.n, "d": prob.d, "k": prob.k,
                           "kmeans_melhor_sse": km["melhor_sse"], "kmeans_tempo_s": km["tempo_s"]})
        print(f"\n== {nome}: n={prob.n} d={prob.d} k={prob.k} | k-means++ (50 reinícios) SSE={km['melhor_sse']:.4f}")
        por_alg = {}
        for alg, fn in ALGORITMOS.items():
            execs = []
            for s in sementes:
                r = fn(prob, args.max_evals, s)
                r["seed"] = s
                execs.append(r)
                linhas.append({"instancia": nome, "algoritmo": alg, "seed": s, "melhor_sse": r["melhor_sse"],
                               "viavel": r["viavel"], "avaliacoes": r["avaliacoes"], "tempo_s": r["tempo_s"]})
            por_alg[alg] = execs
            v = np.array([r["melhor_sse"] for r in execs])
            q1, q3 = np.percentile(v, [25, 75])
            resumo.append({
                "instancia": nome, "algoritmo": alg, "execucoes": len(v),
                "melhor": v.min(), "media": v.mean(), "desvio_padrao": v.std(ddof=1) if len(v) > 1 else 0.0,
                "mediana": np.median(v), "iqr": q3 - q1,
                "taxa_viavel_%": 100 * np.mean([r["viavel"] for r in execs]),
                "tempo_medio_s": np.mean([r["tempo_s"] for r in execs]),
                "avaliacoes_media": np.mean([r["avaliacoes"] for r in execs]),
                "gap_media_vs_kmeans_%": 100 * (v.mean() - km["melhor_sse"]) / km["melhor_sse"],
                "execucoes_que_atingem_kmeans": int(np.sum(v <= km["melhor_sse"] * (1 + 1e-6))),
            })
            print(f"  {alg:10s} melhor={v.min():.4f} média={v.mean():.4f} ± {resumo[-1]['desvio_padrao']:.4f} "
                  f"| viáveis={resumo[-1]['taxa_viavel_%']:.0f}% | {resumo[-1]['tempo_medio_s']:.2f}s/exec")
        _figuras(nome, prob, por_alg, km, args.max_evals)

    pd.DataFrame(linhas).to_csv(TABLES / "p2_execucoes.csv", index=False)
    res = pd.DataFrame(resumo)
    res.to_csv(TABLES / "p2_resumo.csv", index=False)
    (TABLES / "p2_resumo.md").write_text(res.round(4).to_markdown(index=False), encoding="utf-8")
    pd.DataFrame(ref_linhas).to_csv(TABLES / "p2_referencia_kmeans.csv", index=False)
    cfg = {"max_evals": args.max_evals, "sementes": sementes,
           "parametros": {"AG": genetic.PADRAO, "PSO": swarm.PADRAO, "CLONALG": immune.PADRAO},
           "ambiente": {"python": platform.python_version(), "sistema": platform.platform(),
                        "processador": platform.processor() or platform.machine()}}
    (TABLES / "p2_configuracao.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nTabelas em {TABLES} | figuras em {FIGURES}")


def _figuras(nome, prob, por_alg, km, max_evals):
    grade = np.unique(np.geomspace(1, max_evals, 200).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for alg, execs in por_alg.items():
        m = curva_mediana(execs, grade)
        med = np.nanmedian(m, 0)
        q1, q3 = np.nanpercentile(m, 25, 0), np.nanpercentile(m, 75, 0)
        ax.plot(grade, med, label=alg, color=COR[alg])
        ax.fill_between(grade, q1, q3, color=COR[alg], alpha=0.15, linewidth=0)
    ax.axhline(km["melhor_sse"], color="#0b0b0b", ls="--", lw=1, label="k-means++ (50 reinícios)")
    ax.set_xscale("log")
    ax.set_xlabel("Avaliações da função objetivo (escala log)")
    ax.set_ylabel("Melhor SSE encontrado (soma de dist.²)")
    ax.set_title(f"{nome}: convergência (mediana e IQR de {len(execs)} execuções)")
    ax.legend(fontsize=8)
    lo = km["melhor_sse"]
    fim = max(np.nanpercentile(curva_mediana(por_alg["Aleatória"], grade)[:, -1], 75), lo * 1.05)
    ax.set_ylim(lo * 0.98, lo + (fim - lo) * 3)

    ax = axes[1]
    dados = [[r["melhor_sse"] for r in por_alg[a]] for a in por_alg]
    bp = ax.boxplot(dados, tick_labels=list(por_alg), patch_artist=True, widths=0.5)
    for patch, a in zip(bp["boxes"], por_alg):
        patch.set_facecolor(COR[a])
        patch.set_alpha(0.6)
    for med in bp["medians"]:
        med.set_color("#0b0b0b")
    ax.axhline(km["melhor_sse"], color="#0b0b0b", ls="--", lw=1)
    ax.set_ylabel("SSE final (soma de dist.²)")
    ax.set_title(f"{nome}: SSE final por execução")
    fig.tight_layout()
    fig.savefig(FIGURES / f"p2_{nome}_convergencia_boxplot.png")
    plt.close(fig)

    if hasattr(prob, "tickers"):
        melhor = min((r for execs in por_alg.values() for r in execs), key=lambda r: r["melhor_sse"])
        av = prob.evaluate(melhor["melhor_x"])
        tab = prob.atributos.copy()
        tab["cluster"] = av.rotulos
        tab.sort_values("cluster").to_csv(TABLES / f"p2_{nome}_clusters.csv")
        perfil = tab.groupby("cluster")[ATRIBUTOS_B3].mean()
        perfil["n_acoes"] = tab.groupby("cluster").size()
        perfil["exemplos"] = tab.groupby("cluster").apply(lambda g: ", ".join(g.index[:6]), include_groups=False)
        perfil.to_csv(TABLES / f"p2_{nome}_perfil_clusters.csv")
        fig_clusters(nome, tab, prob.k)



def fig_clusters(nome, tab, k):
    """Dispersão volatilidade × retorno colorida pelo grupo; rotula só as ações dos extremos."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x, y = 100 * tab["vol_anual"], 100 * tab["ret_anual"]
    extremo = (x > x.quantile(0.9)) | (x < x.quantile(0.05)) | (y > y.quantile(0.93)) | (y < y.quantile(0.07))
    for j in range(k):
        s = tab["cluster"] == j
        ax.scatter(x[s], y[s], s=45, color=PALETA[j % 8], edgecolor="white", linewidth=1,
                   label=f"Grupo {j} ({int(s.sum())} ações)")
    for t in tab.index[extremo]:
        ax.annotate(t, (x[t], y[t]), fontsize=7, color="#52514e", xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("Volatilidade anualizada (%)")
    ax.set_ylabel("Retorno log anualizado (%)")
    ax.set_title(f"{nome}: melhor agrupamento (projeção em 2 dos 6 atributos)")
    ax.legend(fontsize=8)
    fig.savefig(FIGURES / f"p2_{nome}_clusters.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
