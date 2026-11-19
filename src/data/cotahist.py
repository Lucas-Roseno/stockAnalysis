"""Leitura do layout de largura fixa do COTAHIST (B3).

Layout oficial (registro tipo 01, 245 caracteres). Posições 1-based, inclusivas:
    01-02 TIPREG   03-10 DATA (AAAAMMDD)   11-12 CODBDI   13-24 CODNEG
    25-27 TPMERC   28-39 NOMRES            40-49 ESPECI
    57-69 PREABE   70-82 PREMAX   83-95 PREMIN   96-108 PREMED   109-121 PREULT  (11v99)
    148-152 TOTNEG  153-170 QUATOT  171-188 VOLTOT (16v99)  211-217 FATCOT

Filtros aplicados:
    TIPREG == "01"   (cotação; descarta header 00 e trailer 99)
    CODBDI == "02"   (lote padrão)
    TPMERC == "010"  (mercado à vista)
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

CAMPOS = {
    "data": (2, 10),
    "codbdi": (10, 12),
    "ticker": (12, 24),
    "tpmerc": (24, 27),
    "nome": (27, 39),
    "especi": (39, 49),
    "abertura": (56, 69),
    "maxima": (69, 82),
    "minima": (82, 95),
    "media": (95, 108),
    "fechamento": (108, 121),
    "negocios": (147, 152),
    "quantidade": (152, 170),
    "volume": (170, 188),
    "fatcot": (210, 217),
}
PRECOS = ["abertura", "maxima", "minima", "media", "fechamento"]


def _linhas(caminho: Path):
    """Itera as linhas de um COTAHIST (.ZIP ou .TXT), em latin-1.

    Um .ZIP pode conter um único COTAHIST (formato da B3) ou vários (ex.: pacote do Kaggle):
    todos os membros .TXT são lidos.
    """
    if caminho.suffix.lower() == ".zip":
        with zipfile.ZipFile(caminho) as zf:
            membros = [m for m in zf.namelist() if m.lower().endswith(".txt")] or zf.namelist()[:1]
            for nome in sorted(membros):
                with zf.open(nome) as fh:
                    yield from io.TextIOWrapper(fh, encoding="latin-1")
    else:
        with open(caminho, encoding="latin-1") as fh:
            yield from fh


def ano_do_arquivo(caminho: Path) -> int | None:
    """Extrai o ano (4 dígitos entre 1986 e 2099) do nome do arquivo, se houver."""
    import re
    anos = [int(a) for a in re.findall(r"(?<!\d)(19[89]\d|20\d\d)(?!\d)", caminho.stem)]
    return anos[-1] if anos else None


def ler_cotahist(caminho: Path | str, tickers: set[str] | None = None) -> pd.DataFrame:
    """Lê um arquivo COTAHIST e devolve um DataFrame com preços já em R$."""
    caminho = Path(caminho)
    regs = []
    for linha in _linhas(caminho):
        if linha[:2] != "01" or linha[10:12] != "02" or linha[24:27] != "010":
            continue
        tk = linha[12:24].strip()
        if tickers is not None and tk not in tickers:
            continue
        regs.append({k: linha[a:b] for k, (a, b) in CAMPOS.items()})
    df = pd.DataFrame(regs, columns=list(CAMPOS))
    if df.empty:
        return df
    for c in ["ticker", "nome", "especi", "codbdi", "tpmerc"]:
        df[c] = df[c].str.strip()
    df["data"] = pd.to_datetime(df["data"], format="%Y%m%d")
    fat = df["fatcot"].astype(int).clip(lower=1)
    for c in PRECOS:
        df[c] = df[c].astype("int64") / 100.0 / fat  # 11v99 e fator de cotação
    df["volume"] = df["volume"].astype("int64") / 100.0
    df["negocios"] = df["negocios"].astype(int)
    df["quantidade"] = df["quantidade"].astype("int64")
    return df.drop(columns=["codbdi", "tpmerc", "fatcot"])


def ler_varios(arquivos: list[Path], tickers: set[str] | None = None) -> pd.DataFrame:
    partes = []
    for arq in sorted(arquivos):
        print(f"  lendo {arq.name} ...", flush=True)
        partes.append(ler_cotahist(arq, tickers))
    df = pd.concat(partes, ignore_index=True)
    return df.sort_values(["ticker", "data"]).drop_duplicates(["ticker", "data"]).reset_index(drop=True)
