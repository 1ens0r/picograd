import pytest
from picograd.engine import Value
from picograd.nn import Neuron
from picograd.graph import trace, graphy


def test_trace():
    n = Neuron(2)
    x = [Value(3.0), Value(-2.0)]
    y = n(x)
    y.backward()

    nodes, edges = trace(y)
    assert y in nodes
    for p in n.parameters():
        assert p in nodes
    assert len(edges) > 0


def test_graphy(tmp_path):
    pytest.importorskip("graphviz")
    n = Neuron(2)
    x = [Value(3.0), Value(-2.0)]
    y = n(x)
    y.backward()

    g = graphy(y)
    g.render(str(tmp_path / "test"), format="svg", cleanup=True)
    assert (tmp_path / "test.svg").exists()
