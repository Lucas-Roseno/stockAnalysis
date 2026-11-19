"""Caminhos e parâmetros globais do projeto (todos relativos à raiz do repositório)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

# Arquivo consolidado gerado por src.data.build_dataset
PRICES_FILE = DATA_PROCESSED / "precos.csv.gz"

# Semente global (Parte 1). A Parte 2 usa uma lista própria de sementes.
SEED = 42

for _p in (DATA_RAW, DATA_PROCESSED, TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
