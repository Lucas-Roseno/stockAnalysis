"""Consolida os COTAHIST de data/raw/ em data/processed/precos.csv.gz.

Passos:
 1. lê todos os COTAHIST_A*.ZIP / *.TXT de data/raw/ (lote padrão, mercado à vista);
 2. mantém apenas ações (ESPECI começando com ON, PN ou UNT — exclui ETFs, BDRs, fundos);
 3. seleciona o universo: ativos negociados em >= `--presenca` dos pregões do período,
    ordenados pela mediana do volume financeiro diário; guarda os `--n-ativos` mais líquidos;
 4. ajusta preços para eventos societários grandes (desdobramentos/grupamentos):
    o COTAHIST NÃO é ajustado. Quando |log(P_t / P_{t-1})| > `--limiar-evento`, o salto é
    tratado como evento — desde que o salto já esteja na abertura — e toda a série anterior
    é multiplicada por Abertura_t / Fechamento_{t-1}.
    Limitação documentada: dividendos e bonificações pequenas não são ajustados, e um
    salto real na abertura maior que o limiar seria tratado como evento.

Uso:
    python -m src.data.build_dataset --inicio 2015 --fim 2025 --n-ativos 60
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_RAW, PRICES_FILE
from src.data.cotahist import PRECOS, ano_do_arquivo, ler_varios


def candidatos_evento(g: pd.DataFrame, limiar: float) -> pd.Series:
    """Pregões em que a ação salta mais que `limiar` (log) já na ABERTURA e mantém no fechamento.

    Movimentos reais de uma ação (ex.: ELET3 +49% em 22/08/2017, GOLL4 -36% em 12/03/2020)
    abrem perto do preço anterior e andam durante o pregão, então não são candidatos.
    """
    g = g.sort_values("data")
    anterior = g["fechamento"].shift(1)
    r_fech = np.log(g["fechamento"] / anterior)
    r_abert = np.log(g["abertura"] / anterior)
    return g.loc[(r_abert.abs() > limiar) & (r_fech.abs() > limiar), "data"]


def ajustar_eventos(g: pd.DataFrame, limiar: float, datas_mercado: set) -> pd.DataFrame:
    g = g.sort_values("data").copy()
    cand = set(candidatos_evento(g, limiar)) - datas_mercado
    eventos = np.where(g["data"].isin(cand).values)[0]
    fator = np.ones(len(g))
    for i in eventos:
        razao = g["abertura"].iloc[i] / g["fechamento"].iloc[i - 1]  # mantém o retorno intradiário
        fator[:i] *= razao
    for c in PRECOS:
        g[c + "_aj"] = g[c] * fator
    g["quantidade_aj"] = g["quantidade"] / fator
    g["evento"] = 0
    g.iloc[eventos, g.columns.get_loc("evento")] = 1
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicio", type=int, default=2015)
    ap.add_argument("--fim", type=int, default=2025)
    ap.add_argument("--n-ativos", type=int, default=60)
    ap.add_argument("--presenca", type=float, default=0.95)
    ap.add_argument("--limiar-evento", type=float, default=0.40)
    ap.add_argument("--max-eventos-dia", type=int, default=3)
    ap.add_argument("--max-buraco-dias", type=int, default=15)
    ap.add_argument("--raw", default=str(DATA_RAW), help="pasta com os COTAHIST (padrão: data/raw)")
    args = ap.parse_args()

    # Aceita o formato da B3 (COTAHIST_AAAA.ZIP) e cópias de terceiros (ex.: Kaggle), em
    # subpastas e com nomes livres. Arquivos com ano no nome fora do período são pulados;
    # os demais são lidos e filtrados pelas datas dos registros.
    arquivos = [
        p for p in Path(args.raw).rglob("*")
        if p.is_file() and p.suffix.lower() in {".zip", ".txt"}
        and (ano_do_arquivo(p) is None or args.inicio <= ano_do_arquivo(p) <= args.fim)
    ]
    if not arquivos:
        raise SystemExit(f"Nenhum COTAHIST em {args.raw}. Rode antes: python -m src.data.download_cotahist")

    df = ler_varios(arquivos)
    df = df[(df["data"].dt.year >= args.inicio) & (df["data"].dt.year <= args.fim)]
    anos = df.groupby(df["data"].dt.year)["data"].nunique()
    print("Pregões por ano:", anos.to_dict())

    # Buracos no calendário (ex.: um ano faltando) quebram os retornos: o "retorno de 1 dia"
    # entre o último pregão antes do buraco e o primeiro depois cobriria meses. Mantemos só o
    # maior trecho contínuo (sem intervalo > `--max-buraco-dias` dias corridos entre pregões).
    datas = pd.Series(np.sort(df["data"].unique()))
    quebras = np.where(datas.diff().dt.days > args.max_buraco_dias)[0]
    if len(quebras):
        limites = [0, *quebras, len(datas)]
        trechos = [(datas[a], datas[b - 1], b - a) for a, b in zip(limites[:-1], limites[1:])]
        for ini, fim, n in trechos:
            print(f"  trecho contínuo: {ini.date()} a {fim.date()} ({n} pregões)")
        ini, fim, _ = max(trechos, key=lambda t: t[2])
        print(f"[aviso] buraco no calendário — usando só {ini.date()} a {fim.date()}. "
              "Complete os anos que faltam em data/raw/ para usar o período inteiro.")
        df = df[(df["data"] >= ini) & (df["data"] <= fim)]
    df = df[df["especi"].str.match(r"^(ON|PN|UNT)")]
    n_datas = df["data"].nunique()

    estat = df.groupby("ticker").agg(dias=("data", "nunique"), vol_mediano=("volume", "median"))
    estat = estat[estat["dias"] >= args.presenca * n_datas]
    universo = estat.sort_values("vol_mediano", ascending=False).head(args.n_ativos)
    universo["rank_liquidez"] = np.arange(1, len(universo) + 1)
    print(f"Pregões no período: {n_datas} | ativos elegíveis: {len(estat)} | selecionados: {len(universo)}")

    df = df[df["ticker"].isin(universo.index)]
    # Choques de mercado: no mesmo pregão, mais de `--max-eventos-dia` EMPRESAS (raiz do ticker)
    # "saltam" — ex.: 26/10/2026, Ibovespa -13,88% no pregão pós-eleição, com várias ações
    # abrindo -50%. Vários desdobramentos coincidentes no mesmo dia não são plausíveis, então
    # esses pregões não são ajustados.
    cand = pd.concat([candidatos_evento(g, args.limiar_evento).to_frame().assign(ticker=t)
                      for t, g in df.groupby("ticker")])
    empresas_por_dia = cand.assign(empresa=cand["ticker"].str[:4]).groupby("data")["empresa"].nunique()
    datas_mercado = set(empresas_por_dia[empresas_por_dia > args.max_eventos_dia].index)
    for d in sorted(datas_mercado):
        print(f"[aviso] {pd.Timestamp(d).date()}: {empresas_por_dia[d]} empresas saltaram juntas — "
              "tratado como choque de mercado, não como evento societário")
    df = pd.concat([ajustar_eventos(g, args.limiar_evento, datas_mercado) for _, g in df.groupby("ticker")],
                   ignore_index=True)
    df = df.merge(universo[["rank_liquidez"]], left_on="ticker", right_index=True)
    print(f"Eventos societários ajustados: {int(df['evento'].sum())}")

    df.sort_values(["data", "ticker"]).to_csv(PRICES_FILE, index=False, compression="gzip")
    print(f"Salvo em {PRICES_FILE} ({len(df)} linhas)")
    (PRICES_FILE.parent / "instancia_b3.csv").unlink(missing_ok=True)  # recalculada na Parte 2


if __name__ == "__main__":
    main()
