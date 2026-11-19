"""Baixa os arquivos anuais COTAHIST_AAAA.ZIP do site da B3 para data/raw/.

Uso:
    python -m src.data.download_cotahist --inicio 2015 --fim 2025

Fonte: B3 - Séries Históricas
https://www.b3.com.br/pt_br/market-data-e-indices/servicos-de-dados/market-data/historico/mercado-a-vista/series-historicas/
Se o download automático falhar (o site da B3 às vezes bloqueia clientes sem navegador),
baixe os .ZIP manualmente pela página acima e coloque-os em data/raw/ — o restante
do pipeline funciona igual.
"""
import argparse
import time
import urllib.request

from src.config import DATA_RAW

URL = "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A{ano}.ZIP"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) trabalho-ia-cefet"}


def baixar(ano: int, sobrescrever: bool = False) -> None:
    destino = DATA_RAW / f"COTAHIST_A{ano}.ZIP"
    if destino.exists() and not sobrescrever:
        print(f"[ok] {destino.name} já existe")
        return
    req = urllib.request.Request(URL.format(ano=ano), headers=HEADERS)
    print(f"[..] baixando {ano} ...", flush=True)
    with urllib.request.urlopen(req, timeout=120) as resp:
        conteudo = resp.read()
    if not conteudo.startswith(b"PK"):
        raise RuntimeError(f"Resposta para {ano} não é um ZIP — baixe manualmente (ver docstring).")
    destino.write_bytes(conteudo)
    print(f"[ok] {destino.name} ({len(conteudo) / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inicio", type=int, default=2015)
    ap.add_argument("--fim", type=int, default=2025)
    ap.add_argument("--sobrescrever", action="store_true")
    args = ap.parse_args()
    for ano in range(args.inicio, args.fim + 1):
        try:
            baixar(ano, args.sobrescrever)
        except Exception as exc:  # noqa: BLE001
            print(f"[erro] {ano}: {exc}")
        time.sleep(1)


if __name__ == "__main__":
    main()
