"""Figuras da análise exploratória usadas no relatório (mesmo conteúdo de notebooks/eda.ipynb).

Uso:
    python -m src.supervised.eda_figures
"""
import numpy as np
import pandas as pd

from src.config import FIGURES, PRICES_FILE
from src.plotstyle import PALETA, plt
from src.supervised.features import ATRIBUTOS_NUM, montar_base


def main():
    precos = pd.read_csv(PRICES_FILE, parse_dates=["data"])
    px = precos.pivot(index="data", columns="ticker", values="fechamento_aj").sort_index()
    r = np.log(px / px.shift(1)).iloc[1:]
    mkt = r.mean(axis=1)

    # 1) distribuição dos retornos e volatilidade ao longo do tempo
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    v = r.stack().clip(-0.15, 0.15)
    s = r.stack().std()
    axes[0].hist(v, bins=120, color=PALETA[0], density=True, label="Observado")
    xs = np.linspace(-0.15, 0.15, 300)
    axes[0].plot(xs, np.exp(-xs ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi)), color=PALETA[1],
                 label="Normal de mesmo desvio")
    axes[0].set_xlabel("Log-retorno diário (cortado em ±0,15)")
    axes[0].set_ylabel("Densidade")
    axes[0].set_title("(a) Retornos diários das 60 ações: caudas pesadas")
    axes[0].legend()
    vol = mkt.rolling(21).std() * np.sqrt(252)
    axes[1].plot(vol.index, 100 * vol, color=PALETA[0], lw=1.2)
    axes[1].set_xlabel("Data")
    axes[1].set_ylabel("Volatilidade anualizada (%)")
    axes[1].set_title("(b) Volatilidade do mercado (média das ações, janela de 21 pregões)")
    for d, t in [("2020-03-16", "COVID-19"), ("2026-10-26", "pós-eleição")]:
        axes[1].annotate(t, (pd.Timestamp(d), 100 * vol.loc[:d].iloc[-1]), fontsize=8, color="#52514e",
                         xytext=(-55, 0), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_retornos_volatilidade.png")
    plt.close(fig)

    # 2) alvo por ano e sinal individual dos atributos
    base = montar_base(precos, n_ativos=20, horizonte=5)
    bal = base.groupby(base["data"].dt.year)["alvo"].mean()
    rel = base[ATRIBUTOS_NUM].corrwith(base["ret_fut"], method="spearman").sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    axes[0].bar(bal.index.astype(str), 100 * bal.values, color=PALETA[0], edgecolor="white", linewidth=2)
    axes[0].axhline(50, color="#8a8984", ls="--", lw=1)
    axes[0].set_ylim(35, 65)
    axes[0].set_xlabel("Ano")
    axes[0].set_ylabel("Janelas de 5 pregões com alta (%)")
    axes[0].set_title("(a) Proporção da classe 'alta' por ano")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].barh(rel.index, rel.values, color=[PALETA[1] if x < 0 else PALETA[0] for x in rel.values])
    axes[1].set_xlabel("ρ de Spearman com o retorno dos 5 pregões seguintes")
    axes[1].set_title("(b) Sinal individual de cada atributo")
    axes[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_alvo_atributos.png")
    plt.close(fig)
    print(f"Figuras em {FIGURES}")


if __name__ == "__main__":
    main()
