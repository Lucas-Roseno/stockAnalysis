"""Testes mínimos exigidos (seção 8 e Apêndice B): avaliador, solução viável conhecida,
solução inválida, reparo, instância controlada e reprodutibilidade por semente."""
import numpy as np
import pytest

from src.optimization import genetic, immune, swarm
from src.optimization.instances import blobs
from src.optimization.problem import ClusteringProblem, Orcamento

X4 = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]])


def test_sse_solucao_conhecida():
    p = ClusteringProblem(X4, 2)
    av = p.evaluate(np.array([0.0, 0.5, 10.0, 0.5]))
    assert av.viavel
    assert av.sse == pytest.approx(4 * 0.25)          # 4 pontos a 0.5 do centroide
    assert set(av.rotulos[:2]) != set(av.rotulos[2:])  # dois grupos separados


def test_solucao_invalida_cluster_vazio():
    p = ClusteringProblem(X4, 2)
    av = p.evaluate(np.array([0.0, 0.0, 0.0, 0.0]))    # dois centroides idênticos -> 1 grupo vazio
    assert not av.viavel and av.n_vazios == 1


def test_reparo_gera_viavel_e_nao_piora():
    p = ClusteringProblem(X4, 2)
    x = np.array([0.0, 0.0, 0.0, 0.0])
    antes = p.evaluate(x)
    rep = p.repair(x)
    depois = p.evaluate(rep)
    assert depois.viavel
    assert depois.sse <= antes.sse


def test_decodificacao_respeita_limites():
    p = ClusteringProblem(X4, 2)
    C = p.decode(np.array([-100.0, 100.0, 50.0, -5.0]))
    assert (C >= X4.min(0)).all() and (C <= X4.max(0)).all()


def test_contagem_de_avaliacoes_e_orcamento():
    X, _ = blobs()
    p = ClusteringProblem(X, 3)
    for fn in (genetic.run, swarm.run, immune.run):
        r = fn(p, 500, seed=1)
        assert r["avaliacoes"] == 500
        assert r["viavel"]


@pytest.mark.parametrize("fn", [genetic.run, swarm.run, immune.run])
def test_reprodutibilidade(fn):
    X, _ = blobs()
    a = fn(ClusteringProblem(X, 3), 800, seed=7)["melhor_sse"]
    b = fn(ClusteringProblem(X, 3), 800, seed=7)["melhor_sse"]
    assert a == b


def test_instancia_controlada_recupera_grupos():
    X, y = blobs()
    p = ClusteringProblem(X, 3)
    r = genetic.run(p, 3000, seed=3)
    rot = p.evaluate(r["melhor_x"]).rotulos
    # cada nuvem verdadeira deve cair (quase) toda num único grupo
    for g in range(3):
        _, cont = np.unique(rot[y == g], return_counts=True)
        assert cont.max() >= 48


def test_alinhamento_preserva_sse():
    X, _ = blobs()
    p = ClusteringProblem(X, 3)
    rng = np.random.default_rng(0)
    a, b = p.solucao_aleatoria(rng), p.solucao_aleatoria(rng)
    assert p.evaluate(p.alinhar(a, b)).sse == pytest.approx(p.evaluate(a).sse)


def test_orcamento_registra_melhoria_monotonica():
    X, _ = blobs()
    p = ClusteringProblem(X, 3)
    r = swarm.run(p, 600, seed=2)
    assert np.all(np.diff(r["hist_sse"]) < 0)
    assert isinstance(Orcamento(p, 1).esgotado, bool)
