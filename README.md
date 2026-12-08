# Trabalho 2 — Aprendizado de Máquina e Computação Natural (IA 2026/2, CEFET-MG Divinópolis)

**Membros:** Deivy Rossi Teixeira de Melo · Lucas Roseno Medeiros Araújo · **Professor:** Tiago Alves de Oliveira · **Prazo do enunciado:** 03/12/2026 · **Versão:** `v1.0-submissao`

| Parte | Tema |
|---|---|
| 1 — Aprendizado supervisionado | Prever se uma ação da B3 sobe ou cai nos próximos 5 pregões, a partir do histórico COTAHIST |
| 2 — Computação Natural | **Problema 38 — Clustering guiado por AG: representar atribuição de clusters e otimizar métricas** |

> **Base aprovada pelo professor** (17/11/2026): COTAHIST da B3, obtido diretamente do site
> oficial da B3, em vez de uma base do UCI/Kaggle.

---

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate           # Ubuntu/Linux/macOS
python -m pip install -r requirements.txt
```

## Dados

```bash
python -m src.data.download_cotahist --inicio 2013 --fim 2026   # ou baixe manualmente (ver data/README.md)
python -m src.data.build_dataset --inicio 2013 --fim 2026 --n-ativos 60
```

Detalhes, layout e limitações: [`data/README.md`](data/README.md).
Os resultados desta versão usam os ZIPs de 2013 a 2026, com o arquivo de 2026
atualizado até **25/11/2026** (3.449 pregões, 206.540 linhas para 60 ações).
Como o COTAHIST anual de 2026 é atualizado ao longo do ano, um novo download pode
produzir números diferentes; o hash do ZIP usado está em `data/README.md`.
Para testar sem internet: `python -m src.data.make_synthetic` e depois
`python -m src.data.build_dataset --raw data/raw_sintetico --inicio 2018 --fim 2025 --n-ativos 40`.

## Parte 1 — Previsão de direção (classificação)

```bash
python -m src.supervised.train_models --horizonte 5 --n-ativos 20   # teste = 2 últimos anos (auto)
python -m src.supervised.evaluate        # métricas, figuras e IC por bootstrap em blocos
python -m src.supervised.eda_figures     # figuras da EDA usadas no relatório
```

**Tarefa.** Painel (pregão × ação) das 20 ações mais líquidas. Alvo binário:
`alvo = 1` se `log(P[t+5] / P[t]) > 0` (fechamento ajustado), senão 0.

**Atributos** (`src/supervised/features.py`, só usam dados até o dia t): retornos de 1/5/10/21 dias,
volatilidade 5/21, RSI-14, distância às médias móveis 10/21/50, amplitude do dia, volume relativo,
retorno do "mercado" (média das ações) em 1/5 dias, retorno relativo ao mercado, `ticker` e dia da semana (one-hot).

**Protocolo temporal de validação** (`src/supervised/preprocess.py`):
* split **temporal**: treino de 2013 a 2024, teste de jan/2025 a nov/2026 (fora da amostra). Os últimos 5 pregões antes do teste são
  descartados (*purge*), porque o alvo deles depende de preços que já estão no período de teste;
* validação cruzada `PurgedTimeSeriesSplit`: 5 folds de janela expansiva sobre as **datas**,
  com intervalo de 5 pregões entre treino e validação. Não dá para usar estratificação aleatória
  em série temporal: isso vazaria informação do futuro;
* imputação, padronização e one-hot dentro de `Pipeline`/`ColumnTransformer`;
* `GridSearchCV` só no treino, com seleção por F1 macro. O teste é usado uma única vez.

Na versão entregue, o teste vai de **02/01/2025 a 17/11/2026** (9.380 linhas;
os cinco últimos pregões da base ainda não têm alvo de cinco pregões futuros).
Os resultados do teste são apresentados em `results/tables/parte1_resumo.md` e no relatório.

| Modelo | Hiperparâmetros investigados |
|---|---|
| Árvore de Decisão | `max_depth` {3,5,8,∞}, `criterion` {gini, entropy}, `min_samples_leaf` {1,100} |
| KNN | `k` {5,15,51,151} × com/sem `StandardScaler` |
| SVM | kernel {linear, rbf} × `C` {0.1, 1} × com/sem escalonamento (treino subamostrado em 6000 linhas por fold, por custo) |
| Random Forest | `n_estimators` {100,300} × `max_depth` {5,10,∞}, `min_samples_leaf`=50 |
| AdaBoost | `n_estimators` {50,200} × `learning_rate` {0.1,0.5,1.0} |
| Baseline | classe majoritária (referência) |

Saídas: `results/tables/parte1_*.csv|md`, `grid_*.csv`; figuras `results/figures/p1_*.png`.

## Parte 2 — Problema 38: clustering com AG, PSO e CLONALG

```bash
python -m pytest -q tests                       # validação do avaliador/restrições
python -m src.optimization.experiment           # 10 execuções × 4 métodos × 3 instâncias
```

### Proposta técnica (formulação)

* **Instâncias** (`src/optimization/instances.py`):
  * `blobs_k3`: 150 pontos 2D em 3 nuvens gaussianas (semente 2026). É a instância controlada, com grupos conhecidos;
  * `b3_k4` e `b3_k6`: as 60 ações mais líquidas da B3 (2018–2024, mesmo período de treino da Parte 1), cada uma descrita por 6 atributos
    padronizados: retorno anualizado, volatilidade, beta, correlação com o mercado, máximo drawdown
    e log do volume. Agrupar ações por perfil de risco e retorno.
* **Variáveis de decisão:** k centroides em R^d. **Representação comum:** vetor real de k·d posições,
  limitado à caixa [min, max] de cada atributo.
* **Decodificação:** cada objeto vai para o centroide mais próximo.
* **Função objetivo (minimizar):** SSE = Σ‖xᵢ − c_g(i)‖², a dispersão intracluster.
* **Restrição:** nenhum cluster vazio. **Reparo:** o centroide vazio é movido para o objeto mais
  distante do próprio centroide. Isso sempre restaura a viabilidade e não aumenta o SSE.
* **Orçamento:** 10 000 avaliações por execução, para os três métodos. **Sementes:** 101–110.
* **Referências:** busca aleatória com o mesmo orçamento e k-means++ (50 reinícios), implementado em NumPy.

| Método | Arquivo | Operadores principais |
|---|---|---|
| AG | `genetic.py` | torneio 3; cruzamento uniforme por centroide com mistura aritmética, **após alinhar centroides** (húngaro); mutação gaussiana + reinício de centroide; elitismo 2; pop 50 |
| PSO | `swarm.py` | PSO contínuo gbest, inércia 0,9→0,4, c1=c2=1,5, vmax=0,2·amplitude, projeção na caixa, alinhamento de rótulos ao gbest; enxame 30 |
| CLONALG | `immune.py` | afinidade = SSE normalizado; clones ∝ 1/rank (β=1); hipermutação gaussiana com taxa exp(−3·afinidade) + reatribuição de centroide; edição de receptores (2 piores); pop 20 |

Saídas: `results/tables/p2_*.csv|md` (melhor, média, desvio, mediana, IQR, % viável, tempo,
avaliações, gap vs. k-means) e `results/figures/p2_*` (convergência por avaliações, boxplots,
grupos de ações).

## Análise exploratória

`notebooks/eda.ipynb`: cobertura, liquidez, eventos societários, caudas pesadas e regimes de
volatilidade, correlações, balanceamento do alvo e sinal dos atributos.

## Relatório

`reports/relatorio.pdf`, gerado a partir de `reports/relatorio.tex` (as figuras vêm de `results/figures/`):

```bash
cd reports && pdflatex relatorio.tex && pdflatex relatorio.tex
```


## Estrutura

```
src/
  config.py, plotstyle.py
  data/          download_cotahist.py · cotahist.py · build_dataset.py · make_synthetic.py
  supervised/    features.py · preprocess.py · train_models.py · evaluate.py
  optimization/  problem.py · instances.py · genetic.py · swarm.py · immune.py · reference.py · experiment.py
tests/           test_problem.py
notebooks/       eda.ipynb
data/            raw/ (COTAHIST, não versionado) · processed/
results/         tables/ · figures/
reports/         relatorio.pdf
```

## Reprodutibilidade

Sementes: Parte 1 `SEED=42` (`src/config.py`); Parte 2 sementes 101–110 (`experiment.py`).
Todos os caminhos são relativos à raiz do repositório.
