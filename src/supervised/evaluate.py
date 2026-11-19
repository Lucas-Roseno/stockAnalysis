"""Parte 1 — gera figuras e tabelas a partir dos resultados de train_models.py.

Uso:
    python -m src.supervised.evaluate
"""
from __future__ import annotations

import ast

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.config import FIGURES, RESULTS, SEED, TABLES
from src.plotstyle import PALETA, SEQ_AZUL, plt
from src.supervised.features import ATRIBUTOS_CAT, ATRIBUTOS_NUM
from src.supervised.preprocess import preprocessador, split_temporal

MODELOS = ["Árvore de Decisão", "KNN", "SVM", "Random Forest", "AdaBoost"]
METRICAS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"]
ROTULO = {"accuracy": "Acurácia", "precision_macro": "Precisão macro", "recall_macro": "Revocação macro",
          "f1_macro": "F1 macro", "roc_auc": "ROC-AUC"}


def _grid(nome):
    from src.supervised.train_models import _slug
    g = pd.read_csv(TABLES / f"grid_{_slug(nome)}.csv")
    if "param_prep__num__scaler" in g:
        g["escala"] = np.where(g["param_prep__num__scaler"].astype(str).str.contains("Standard"),
                               "Com StandardScaler", "Sem escalonamento")
    return g


def tabela_resumo():
    cv = pd.read_csv(TABLES / "parte1_cv.csv")
    te = pd.read_csv(TABLES / "parte1_teste.csv")
    linhas = []
    for _, r in cv.iterrows():
        t = te[te["modelo"] == r["modelo"]].iloc[0]
        linha = {"Modelo": r["modelo"]}
        for m in METRICAS:
            linha[f"{ROTULO[m]} (CV)"] = f"{r[f'cv_{m}_media']:.3f} ± {r[f'cv_{m}_dp']:.3f}"
        for m in METRICAS:
            linha[f"{ROTULO[m]} (teste)"] = f"{t[m]:.3f}"
        linhas.append(linha)
    df = pd.DataFrame(linhas)
    df.to_csv(TABLES / "parte1_resumo.csv", index=False)
    (TABLES / "parte1_resumo.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    return df


def fig_metricas_teste():
    te = pd.read_csv(TABLES / "parte1_teste.csv")
    cv = pd.read_csv(TABLES / "parte1_cv.csv")
    nomes = te["modelo"].tolist()
    x = np.arange(len(nomes))
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.38
    ax.bar(x - w / 2, cv["cv_f1_macro_media"], w, yerr=cv["cv_f1_macro_dp"], label="Validação cruzada (média ± dp)",
           color=PALETA[0], edgecolor="white", linewidth=2, capsize=3)
    ax.bar(x + w / 2, te["f1_macro"], w, label="Teste (fora da amostra)", color=PALETA[1],
           edgecolor="white", linewidth=2)
    ax.axhline(0.5, color="#8a8984", ls="--", lw=1)
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in nomes], fontsize=8)
    ax.set_ylabel("F1 macro (adimensional)")
    ax.set_title("F1 macro por modelo — validação cruzada temporal vs. teste")
    ax.set_ylim(0, max(0.7, te["f1_macro"].max() + 0.1))
    ax.legend(loc="upper right")
    fig.savefig(FIGURES / "p1_f1_cv_vs_teste.png")
    plt.close(fig)


def fig_confusao():
    pr = pd.read_csv(RESULTS / "parte1_predicoes_teste.csv.gz")
    disponiveis = [m for m in MODELOS if m in pr]
    fig, axes = plt.subplots(1, len(disponiveis), figsize=(3.2 * len(disponiveis), 3.2))
    for ax, m in zip(np.atleast_1d(axes), disponiveis):
        cm = confusion_matrix(pr["alvo"], pr[m], labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Queda", "Alta"]).plot(ax=ax, cmap=SEQ_AZUL, colorbar=False)
        ax.set_title(m, fontsize=10)
        ax.grid(False)
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
    fig.suptitle("Matrizes de confusão no conjunto de teste", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "p1_matrizes_confusao.png")
    plt.close(fig)


def fig_knn_svm_escala():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    g = _grid("KNN")
    for i, (esc, d) in enumerate(g.groupby("escala")):
        d = d.sort_values("param_clf__n_neighbors")
        axes[0].errorbar(d["param_clf__n_neighbors"], d["mean_test_f1_macro"], yerr=d["std_test_f1_macro"],
                         marker="o", ms=6, capsize=3, label=esc, color=PALETA[i])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("k (número de vizinhos, escala log)")
    axes[0].set_ylabel("F1 macro na validação cruzada")
    axes[0].set_title("KNN: efeito de k e do escalonamento")
    axes[0].legend()

    g = _grid("SVM")
    g["config"] = g["param_clf__estimator__kernel"] + ", C=" + g["param_clf__estimator__C"].astype(str)
    configs = sorted(g["config"].unique())
    x = np.arange(len(configs))
    w = 0.38
    for i, esc in enumerate(["Com StandardScaler", "Sem escalonamento"]):
        d = g[g["escala"] == esc].set_index("config").loc[configs]
        axes[1].bar(x + (i - 0.5) * w, d["mean_test_f1_macro"], w, yerr=d["std_test_f1_macro"], capsize=3,
                    label=esc, color=PALETA[i], edgecolor="white", linewidth=2)
    axes[1].set_xticks(x, configs, fontsize=8)
    axes[1].set_ylabel("F1 macro na validação cruzada")
    axes[1].set_title("SVM: kernel, C e escalonamento")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "p1_knn_svm_escalonamento.png")
    plt.close(fig)


def fig_ensembles():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    g = _grid("Árvore de Decisão")
    g["prof"] = g["param_clf__max_depth"].fillna(-1).astype(int).astype(str).replace("-1", "sem limite")
    for i, (crit, d) in enumerate(g[g["param_clf__min_samples_leaf"] == 100].groupby("param_clf__criterion")):
        axes[0].plot(d["prof"], d["mean_test_f1_macro"], marker="o", ms=6, label=f"critério={crit}", color=PALETA[i])
    axes[0].set_xlabel("Profundidade máxima")
    axes[0].set_ylabel("F1 macro na validação cruzada")
    axes[0].set_title("Árvore (min_samples_leaf=100)")
    axes[0].legend()

    g = _grid("Random Forest")
    g["prof"] = g["param_clf__max_depth"].fillna(-1).astype(int).astype(str).replace("-1", "sem limite")
    for i, (n, d) in enumerate(g.groupby("param_clf__n_estimators")):
        axes[1].plot(d["prof"], d["mean_test_f1_macro"], marker="o", ms=6, label=f"{n} árvores", color=PALETA[i])
    axes[1].set_xlabel("Profundidade máxima das árvores")
    axes[1].set_title("Random Forest")
    axes[1].legend()

    g = _grid("AdaBoost")
    for i, (n, d) in enumerate(g.groupby("param_clf__n_estimators")):
        d = d.sort_values("param_clf__learning_rate")
        axes[2].plot(d["param_clf__learning_rate"], d["mean_test_f1_macro"], marker="o", ms=6,
                     label=f"{n} estimadores", color=PALETA[i])
    axes[2].set_xlabel("Taxa de aprendizado")
    axes[2].set_title("AdaBoost (tocos de decisão)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "p1_arvore_rf_adaboost.png")
    plt.close(fig)


def fig_importancias():
    caminho = RESULTS / "models" / "random_forest.joblib"
    if not caminho.exists():
        return
    pipe = joblib.load(caminho)
    nomes = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=nomes)
    imp.index = [i.replace("num__", "").replace("cat__", "") for i in imp.index]
    imp = imp.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(imp.index, imp.values, color=PALETA[0], edgecolor="white", linewidth=2)
    ax.set_xlabel("Importância média de impureza (soma = 1)")
    ax.set_title("Random Forest — 15 atributos mais importantes")
    fig.savefig(FIGURES / "p1_rf_importancias.png")
    plt.close(fig)


def fig_arvore_interpretavel():
    """Árvore rasa (profundidade 3) treinada só no treino, para leitura das regras."""
    base = pd.read_csv(RESULTS / "parte1_base.csv.gz", parse_dates=["data"])
    import json
    info = json.loads((TABLES / "parte1_info.json").read_text(encoding="utf-8"))
    inicio_teste = pd.Timestamp(info["teste"][0])
    treino, _ = split_temporal(base, str(inicio_teste.date()), info["horizonte"])
    prep = preprocessador(escalonar=False)  # sem escala: limiares ficam nas unidades originais
    X = prep.fit_transform(treino[ATRIBUTOS_NUM + ATRIBUTOS_CAT])
    arv = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=SEED).fit(X, treino["alvo"])
    nomes = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(arv, feature_names=nomes, class_names=["Queda", "Alta"], filled=True, rounded=True,
              fontsize=7, ax=ax, impurity=False, proportion=True)
    ax.set_title("Árvore de decisão de profundidade 3 (para interpretação das regras)")
    fig.savefig(FIGURES / "p1_arvore_regras.png")
    plt.close(fig)
    from sklearn.tree import export_text
    (TABLES / "parte1_arvore_regras.txt").write_text(export_text(arv, feature_names=nomes), encoding="utf-8")


def bootstrap_teste(n_boot: int = 1000, bloco: int = 10):
    """IC 95% das métricas de teste por bootstrap em BLOCOS de datas.

    As linhas de teste não são independentes: as 20 ações de um mesmo dia andam juntas e os alvos
    de 5 pregões se sobrepõem. Reamostramos blocos de `bloco` pregões consecutivos (todas as ações
    do bloco juntas), o que preserva essa dependência e evita intervalos estreitos demais.
    """
    from sklearn.metrics import accuracy_score, f1_score
    pr = pd.read_csv(RESULTS / "parte1_predicoes_teste.csv.gz", parse_dates=["data"])
    modelos = [m for m in ["Baseline (classe majoritária)"] + MODELOS if m in pr]
    datas = np.sort(pr["data"].unique())
    blocos = [datas[i:i + bloco] for i in range(0, len(datas), bloco)]
    idx_bloco = [np.where(pr["data"].isin(b).values)[0] for b in blocos]
    rng = np.random.default_rng(SEED)
    amostras = {m: {"f1": [], "acc": [], "ret": []} for m in modelos}
    for _ in range(n_boot):
        esc = rng.integers(0, len(blocos), len(blocos))
        ii = np.concatenate([idx_bloco[j] for j in esc])
        y = pr["alvo"].values[ii]
        rf = pr["ret_fut"].values[ii]
        for m in modelos:
            p = pr[m].values[ii]
            amostras[m]["f1"].append(f1_score(y, p, average="macro", zero_division=0))
            amostras[m]["acc"].append(accuracy_score(y, p))
            amostras[m]["ret"].append(100 * (rf[p == 1].mean() - rf.mean()) if (p == 1).any() else np.nan)
    linhas = []
    base_acc = np.array(amostras[modelos[0]]["acc"])
    for m in modelos:
        f1, acc, ret = (np.array(amostras[m][k]) for k in ("f1", "acc", "ret"))
        linhas.append({
            "Modelo": m,
            "F1 macro (IC 95%)": f"{np.percentile(f1, 2.5):.3f} – {np.percentile(f1, 97.5):.3f}",
            "Acurácia (IC 95%)": f"{np.percentile(acc, 2.5):.3f} – {np.percentile(acc, 97.5):.3f}",
            "P(acurácia > baseline)": f"{np.mean(acc > base_acc):.2f}" if m != modelos[0] else "—",
            "Excesso de retorno 5d quando prevê alta, p.p. (IC 95%)":
                f"{np.nanpercentile(ret, 2.5):+.3f} – {np.nanpercentile(ret, 97.5):+.3f}",
        })
    df = pd.DataFrame(linhas)
    df.to_csv(TABLES / "parte1_bootstrap_teste.csv", index=False)
    (TABLES / "parte1_bootstrap_teste.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    return df


def main():
    print(tabela_resumo().to_string(index=False))
    fig_metricas_teste()
    fig_confusao()
    fig_knn_svm_escala()
    fig_ensembles()
    fig_importancias()
    fig_arvore_interpretavel()
    print(bootstrap_teste().to_string(index=False))
    print(f"Figuras em {FIGURES}")


if __name__ == "__main__":
    main()
