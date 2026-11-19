# Dados

## Fonte

**B3 — Séries Históricas de Cotações (COTAHIST)**, arquivos anuais `COTAHIST_AAAA.ZIP`.
Página oficial: https://www.b3.com.br/pt_br/market-data-e-indices/servicos-de-dados/market-data/historico/mercado-a-vista/series-historicas/
Layout dos campos: documento "SeriesHistoricas_Layout.pdf" na mesma página.

Os arquivos são públicos e gratuitos, mas **não são redistribuídos neste repositório** (são grandes,
~90 MB por ano descompactado). Use o script de download.

## Arquivos usados neste trabalho

| Anos | Origem | Observação |
|---|---|---|
| 2012–2022 | Cópia dos COTAHIST originais publicada no Kaggle ([B3 Stock Market Data: Unveiling Brazilian Trading](https://www.kaggle.com/datasets/gabrielluizone/b3-data-analyctis), licença CC0) | Conferidos: cabeçalho oficial da B3, registros de 245 posições, ZIPs íntegros |
| 2023–2026 | Site da B3 (download manual) | 2026 até 11/11/2026. O 2023 do Kaggle ia só até 29/05/2023 e foi substituído |

Período usado: 2013-01-02 a 2026-11-11, 3 440 pregões contínuos, 60 ações.

## Como obter

```bash
python -m src.data.download_cotahist --inicio 2015 --fim 2025   # baixa para data/raw/
python -m src.data.build_dataset --inicio 2015 --fim 2025 --n-ativos 60
```

O download automático costuma falhar (o site exige uma janela de validação). Para baixar manualmente:
escolha o ano em "Séries Anuais" na página acima. O popup pode mostrar "404", mas o arquivo é baixado
mesmo assim. Coloque os `.ZIP` em `data/raw/`.
`build_dataset` também aceita ZIPs com vários `.TXT` e nomes livres (ex.: pacotes do Kaggle) e avisa se
houver buraco no calendário (nesse caso usa só o maior trecho contínuo).

## O que `build_dataset` gera

`data/processed/precos.csv.gz` — uma linha por (pregão, ação) para as 60 ações mais líquidas
presentes em ≥ 95 % dos pregões do período. Filtros: registro tipo 01, lote padrão (CODBDI 02),
mercado à vista (TPMERC 010), ESPECI ON/PN/UNT.

| coluna | descrição |
|---|---|
| `data`, `ticker`, `nome`, `especi` | identificação |
| `abertura`, `maxima`, `minima`, `media`, `fechamento` | preços em R$ (já divididos pelo fator de cotação) |
| `*_aj` | preços ajustados para desdobramentos/grupamentos detectados |
| `negocios`, `quantidade`, `volume` | nº de negócios, quantidade de títulos, volume financeiro (R$) |
| `evento` | 1 no pregão em que um evento societário foi detectado |
| `rank_liquidez` | 1 = mais líquida (mediana do volume diário) |

## Limitações conhecidas

* O COTAHIST **não ajusta** proventos. Desdobramentos/grupamentos são detectados por saltos de
  |log-retorno| > 0,40 **já na abertura** (35 eventos entre 2013 e 2026). Dividendos e bonificações
  pequenas não são ajustados.
* Choques de mercado não são confundidos com desdobramentos: em 26/10/2026 (pregão pós-eleição,
  Ibovespa −13,88%) oito empresas abriram ~−50%. Como mais de 3 empresas saltaram no mesmo dia,
  o pregão é tratado como movimento real e não é ajustado.
* Viés de sobrevivência: só entram ações negociadas em quase todo o período (empresas que
  deixaram a bolsa ficam de fora).

## Dados sintéticos (só para testes)

`python -m src.data.make_synthetic` gera COTAHIST falsos no mesmo layout em `data/raw_sintetico/`,
para testar o pipeline sem internet. **Não usar nos resultados do relatório.**
