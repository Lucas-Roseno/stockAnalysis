"""Parte 1 — treina e compara Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost.

Protocolo (igual para todos os modelos):
  * mesma base, mesmo split temporal treino/teste (com purge de H pregões);
  * GridSearchCV com PurgedTimeSeriesSplit (5 folds, gap = H) SOMENTE no treino;
  * critério de seleção: F1 macro médio na validação; o teste é usado uma única vez no final;
  * pré-processamento dentro do Pipeline (sem vazamento).

Uso:
    python -m src.supervised.train_models --horizonte 5 --n-ativos 20 --inicio-teste 2024-01-01
Saídas em results/tables/ e results/models/.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import PRICES_FILE, RESULTS, SEED, TABLES
from src.supervised.features import ATRIBUTOS_CAT, ATRIBUTOS_NUM, montar_base
from src.supervised.preprocess import PurgedTimeSeriesSplit, Subamostra, preprocessador, split_temporal

SCORING = {
    "accuracy": "accuracy",
    "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "roc_auc": "roc_auc",
}
ESCALAS = [StandardScaler(), "passthrough"]  # KNN/SVM: compara com e sem escalonamento


def modelos(max_svm: int):
    return {
        "Baseline (classe majoritária)": (DummyClassifier(strategy="most_frequent"), {}),
        "Árvore de Decisão": (
            DecisionTreeClassifier(random_state=SEED),
            {"clf__max_depth": [3, 5, 8, None],
             "clf__criterion": ["gini", "entropy"],
             "clf__min_samples_leaf": [1, 100]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"clf__n_neighbors": [5, 15, 51, 151],
             "prep__num__scaler": ESCALAS},
        ),
        "SVM": (
            Subamostra(SVC(random_state=SEED), max_n=max_svm, random_state=SEED),
            {"clf__estimator__kernel": ["linear", "rbf"],
             "clf__estimator__C": [0.1, 1.0],
             "prep__num__scaler": ESCALAS},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"clf__n_estimators": [100, 300],
             "clf__max_depth": [5, 10, None],
             "clf__min_samples_leaf": [50]},
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=SEED),
            {"clf__n_estimators": [50, 200],
             "clf__learning_rate": [0.1, 0.5, 1.0]},
        ),
    }


def _score_continuo(est, X):
    if hasattr(est, "predict_proba"):
        try:
            return est.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return est.decision_function(X)


def metricas(y, pred, score) -> dict:
    out = {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
    }
    try:
        out["roc_auc"] = roc_auc_score(y, score)
    except ValueError:
        out["roc_auc"] = np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizonte", type=int, default=5)
    ap.add_argument("--n-ativos", type=int, default=20)
    ap.add_argument("--inicio-teste", default="auto",
                    help="data AAAA-MM-DD ou 'auto' = 1º de janeiro do penúltimo ano disponível")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-svm", type=int, default=6000)
    ap.add_argument("--apenas", nargs="*", help="treina só os modelos indicados")
    args = ap.parse_args()

    precos = pd.read_csv(PRICES_FILE, parse_dates=["data"])
    base = montar_base(precos, args.n_ativos, args.horizonte)
    if args.inicio_teste == "auto":
        args.inicio_teste = f"{base['data'].max().year - 1}-01-01"
    treino, teste = split_temporal(base, args.inicio_teste, args.horizonte)
    X_cols = ATRIBUTOS_NUM + ATRIBUTOS_CAT
    Xtr, ytr, gtr = treino[X_cols], treino["alvo"].values, treino["data"].values
    Xte, yte = teste[X_cols], teste["alvo"].values

    info = {
        "horizonte": args.horizonte, "n_ativos": int(base["ticker"].nunique()),
        "tickers": sorted(base["ticker"].unique().tolist()),
        "treino": [str(treino["data"].min().date()), str(treino["data"].max().date()), len(treino)],
        "teste": [str(teste["data"].min().date()), str(teste["data"].max().date()), len(teste)],
        "prop_alta_treino": float(ytr.mean()), "prop_alta_teste": float(yte.mean()),
        "folds": args.folds, "seed": SEED, "max_svm": args.max_svm,
    }
    print(json.dumps(info, indent=1, ensure_ascii=False))
    (TABLES / "parte1_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    base.to_csv(RESULTS / "parte1_base.csv.gz", index=False, compression="gzip")

    cv = PurgedTimeSeriesSplit(n_splits=args.folds, gap=args.horizonte)
    (RESULTS / "models").mkdir(exist_ok=True)
    linhas_cv, linhas_teste, preds = [], [], {"data": teste["data"], "ticker": teste["ticker"],
                                               "alvo": yte, "ret_fut": teste["ret_fut"]}
    for nome, (est, grade) in modelos(args.max_svm).items():
        if args.apenas and nome not in args.apenas:
            continue
        pipe = Pipeline([("prep", preprocessador()), ("clf", est)])
        gs = GridSearchCV(pipe, grade or {"clf__strategy": ["most_frequent"]}, scoring=SCORING,
                          refit="f1_macro", cv=cv, n_jobs=1, error_score="raise")
        t0 = time.perf_counter()
        gs.fit(Xtr, ytr, groups=gtr)
        dt = time.perf_counter() - t0

        res = pd.DataFrame(gs.cv_results_)
        res["params"] = res["params"].astype(str)
        res.to_csv(TABLES / f"grid_{_slug(nome)}.csv", index=False)
        i = gs.best_index_
        linha = {"modelo": nome, "melhores_params": str(gs.best_params_), "tempo_grid_s": round(dt, 1)}
        for m in SCORING:
            linha[f"cv_{m}_media"] = res.loc[i, f"mean_test_{m}"]
            linha[f"cv_{m}_dp"] = res.loc[i, f"std_test_{m}"]
        linhas_cv.append(linha)

        pred = gs.predict(Xte)
        score = _score_continuo(gs.best_estimator_, Xte)
        mt = {"modelo": nome, **metricas(yte, pred, score)}
        # leitura econômica simples: retorno médio futuro quando o modelo prevê "alta"
        rf = teste["ret_fut"].values
        mt["ret_medio_previsto_alta_%"] = 100 * rf[pred == 1].mean() if (pred == 1).any() else np.nan
        mt["ret_medio_todos_%"] = 100 * rf.mean()
        mt["frac_prev_alta"] = pred.mean()
        linhas_teste.append(mt)
        preds[nome] = pred
        joblib.dump(gs.best_estimator_, RESULTS / "models" / f"{_slug(nome)}.joblib")
        print(f"{nome:32s} CV F1={linha['cv_f1_macro_media']:.3f}±{linha['cv_f1_macro_dp']:.3f} | "
              f"teste F1={mt['f1_macro']:.3f} acc={mt['accuracy']:.3f} | {dt:.0f}s | {gs.best_params_}")

    pd.DataFrame(linhas_cv).to_csv(TABLES / "parte1_cv.csv", index=False)
    pd.DataFrame(linhas_teste).to_csv(TABLES / "parte1_teste.csv", index=False)
    pd.DataFrame(preds).to_csv(RESULTS / "parte1_predicoes_teste.csv.gz", index=False, compression="gzip")
    print(f"Tabelas em {TABLES}")


def _slug(nome: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode()
    return "".join(c if c.isalnum() else "_" for c in s.lower()).strip("_")


if __name__ == "__main__":
    main()
