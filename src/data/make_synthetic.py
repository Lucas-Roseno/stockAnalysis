"""Gera arquivos COTAHIST *sintéticos* (mesmo layout de 245 colunas) para testar o pipeline
sem internet. NÃO usar nos resultados do relatório.

Uso:
    python -m src.data.make_synthetic --inicio 2018 --fim 2025 --saida data/raw_sintetico
"""
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def _num(v: float, largura: int) -> str:
    return str(int(round(v * 100))).zfill(largura)


def linha_cotahist(data, ticker, especi, o, h, l, c, neg, qtd, vol) -> str:
    s = (
        "01" + data.strftime("%Y%m%d") + "02" + ticker.ljust(12) + "010"
        + ticker[:4].ljust(12) + especi.ljust(10) + " " * 3 + " " * 4
        + _num(o, 13) + _num(h, 13) + _num(l, 13) + _num((h + l) / 2, 13) + _num(c, 13)
        + _num(c, 13) + _num(c, 13) + str(neg).zfill(5) + str(qtd).zfill(18) + _num(vol, 18)
        + "0" * 13 + "0" + "99991231" + "0000001" + "0" * 13 + "BRXXXXXXXXXX" + "100"
    )
    assert len(s) == 245, len(s)
    return s


def gerar(inicio: int, fim: int, n_ativos: int, seed: int) -> dict[int, list[str]]:
    rng = np.random.default_rng(seed)
    datas = pd.bdate_range(f"{inicio}-01-01", f"{fim}-12-31")
    n = len(datas)
    n_setores = 5
    setor = rng.integers(0, n_setores, n_ativos)
    beta_setor = rng.uniform(0.5, 1.5, n_setores)
    vol_setor = rng.uniform(0.012, 0.03, n_setores)
    drift_setor = rng.normal(0.0002, 0.0003, n_setores)
    mercado = rng.normal(0.0003, 0.011, n)
    fator_setor = rng.normal(0, 0.008, (n, n_setores))
    linhas: dict[int, list[str]] = {a: [] for a in range(inicio, fim + 1)}
    for i in range(n_ativos):
        s = setor[i]
        idio = rng.normal(0, vol_setor[s], n)
        # pequena previsibilidade de curto prazo (reversão à média) para o teste não ser trivial
        r = drift_setor[s] + beta_setor[s] * mercado + fator_setor[:, s] + idio
        r[1:] -= 0.05 * r[:-1]
        preco = 20 * np.exp(np.cumsum(r)) * rng.uniform(0.5, 3)
        if i == 0:  # um desdobramento 2:1 para testar o ajuste
            preco[n // 2:] /= 2
        ticker = f"SINT{i:02d}" + ("3" if i % 2 else "4")
        especi = "ON NM" if i % 2 else "PN N1"
        liq = rng.uniform(1e6, 1e8)
        for t, d in enumerate(datas):
            c = preco[t]
            o = c * np.exp(rng.normal(0, 0.005))
            h = max(o, c) * (1 + abs(rng.normal(0, 0.007)))
            l = min(o, c) * (1 - abs(rng.normal(0, 0.007)))
            vol = liq * np.exp(rng.normal(0, 0.4))
            qtd = int(vol / c)
            linhas[d.year].append(linha_cotahist(d, ticker, especi, o, h, l, c, rng.integers(100, 9999), qtd, vol))
    return linhas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicio", type=int, default=2018)
    ap.add_argument("--fim", type=int, default=2025)
    ap.add_argument("--n-ativos", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--saida", default="data/raw_sintetico")
    args = ap.parse_args()
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    for ano, ls in gerar(args.inicio, args.fim, args.n_ativos, args.seed).items():
        header = "00COTAHIST." + str(ano) + "BOVESPA " + "20990101"
        conteudo = header.ljust(245) + "\n" + "\n".join(ls) + "\n" + "99COTAHIST".ljust(245) + "\n"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"COTAHIST_A{ano}.TXT", conteudo.encode("latin-1"))
        (saida / f"COTAHIST_A{ano}.ZIP").write_bytes(buf.getvalue())
        print(f"{saida / f'COTAHIST_A{ano}.ZIP'}: {len(ls)} registros")


if __name__ == "__main__":
    main()
