import math
import numpy as np
import torch
from picograd.engine import Value
from picograd.nn import Neuron, Layer, MLP


def test_engine():
    a = Value(5)

    b = a * 10 + a**2
    c = b.relu() + b*2
    d = c + b * a.relu()
    e = d**2
    e.backward()

    apg, epg = a, e

    a = torch.tensor([5.0]).double()
    a.requires_grad = True
    b = a * 10 + a**2
    c = b.relu() + b*2
    d = c + b * a.relu()
    e = d**2
    e.backward()

    apt, ept = a, e

    # forward pass went well
    assert epg.data == ept.data.item()

    # backward pass went well
    assert apg.grad == apt.grad.item()


def test_ops_against_torch():
    a = Value(-4.0)
    b = Value(2.0)
    c = a + b
    d = a * b + b**3
    c += c + 1
    c += 1 + c + (-a)
    d += d * 2 + (b + a).relu()
    d += 3 * d + (b - a).relu()
    e = c - d
    f = e**2
    g = f / 2.0
    g += 10.0 / f
    g += 2.0 - a
    g += (a / b) + (b**0.5) + (b**-1) + (b**0)
    g.backward()
    apg, bpg, gpg = a, b, g

    a = torch.tensor(-4.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    c = a + b
    d = a * b + b**3
    c = c + c + 1
    c = c + 1 + c + (-a)
    d = d + d * 2 + (b + a).relu()
    d = d + 3 * d + (b - a).relu()
    e = c - d
    f = e**2
    g = f / 2.0
    g = g + 10.0 / f
    g = g + (2.0 - a)
    g = g + (a / b) + (b**0.5) + (b**-1) + (b**0)
    g.backward()

    assert math.isclose(gpg.data, g.item(), rel_tol=1e-6)
    assert math.isclose(apg.grad, a.grad.item(), rel_tol=1e-6)
    assert math.isclose(bpg.grad, b.grad.item(), rel_tol=1e-6)


def test_pow_zero_base_zero_exp():
    x = Value(0.0)
    y = x**0
    y.backward()
    assert y.data == 1.0
    assert x.grad == 0.0


def test_same_node_reuse():
    # a + a
    a = Value(3.0)
    b = a + a
    b.backward()
    assert b.data == 6.0 and a.grad == 2.0

    # a * a
    a = Value(3.0)
    b = a * a
    b.backward()
    assert b.data == 9.0 and a.grad == 6.0

    # a / a
    a = Value(3.0)
    b = a / a
    b.backward()
    assert math.isclose(b.data, 1.0, rel_tol=1e-9)
    assert math.isclose(a.grad, 0.0, abs_tol=1e-9)

    # a - a
    a = Value(3.0)
    b = a - a
    b.backward()
    assert b.data == 0.0 and a.grad == 0.0


def test_activations_and_math():
    # relu: positive, negative, zero
    for val, expected_out, expected_grad in [(2.5, 2.5, 1.0), (-2.5, 0.0, 0.0), (0.0, 0.0, 0.0)]:
        x = Value(val)
        y = x.relu()
        y.backward()
        assert y.data == expected_out
        assert x.grad == expected_grad

    # sigmoid: normal values vs torch
    for val in [-3.0, 0.0, 2.5]:
        x = Value(val)
        y = x.sigmoid()
        y.backward()
        xt = torch.tensor(val, dtype=torch.float64, requires_grad=True)
        yt = torch.sigmoid(xt)
        yt.backward()
        assert math.isclose(y.data, yt.item(), rel_tol=1e-9)
        assert math.isclose(x.grad, xt.grad.item(), rel_tol=1e-9)

    # sigmoid: extreme values (no OverflowError)
    x_hi = Value(1000.0)
    y_hi = x_hi.sigmoid()
    y_hi.backward()
    assert y_hi.data == 1.0 and y_hi.grad == 1.0 and x_hi.grad == 0.0

    x_lo = Value(-1000.0)
    y_lo = x_lo.sigmoid()
    y_lo.backward()
    assert y_lo.data == 0.0 and x_lo.grad == 0.0

    # log vs torch
    x = Value(3.7)
    y = x.log()
    y.backward()
    xt = torch.tensor(3.7, dtype=torch.float64, requires_grad=True)
    yt = torch.log(xt)
    yt.backward()
    assert math.isclose(y.data, yt.item(), rel_tol=1e-9)
    assert math.isclose(x.grad, xt.grad.item(), rel_tol=1e-9)


def test_readme_example():
    x1, x2, w1, w2, b = Value(2.5), Value(-3.0), Value(-1.5), Value(0.7), Value(1.0)
    n = x1 * w1 + x2 * w2 + b
    o = n.sigmoid()
    p = o**2 + (x1 - x2).relu()
    q = p.log()
    r = 6.0 / (w1 * w2) + q * 3
    r.backward()

    x1t = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    x2t = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
    w1t = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)
    w2t = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    nt = x1t * w1t + x2t * w2t + bt
    ot = torch.sigmoid(nt)
    pt = ot**2 + torch.relu(x1t - x2t)
    qt = torch.log(pt)
    rt = 6.0 / (w1t * w2t) + qt * 3
    rt.backward()

    assert math.isclose(r.data, rt.item(), rel_tol=1e-6)
    assert math.isclose(w1.grad, w1t.grad.item(), rel_tol=1e-6)
    assert math.isclose(w2.grad, w2t.grad.item(), rel_tol=1e-6)
    assert math.isclose(b.grad, bt.grad.item(), rel_tol=1e-6)


def test_numpy_scalar_interop():
    ni = np.int64(2)
    nf = np.float64(3.0)

    assert (Value(ni) ** -1).data == 0.5
    assert isinstance(Value(ni).data, float)
    assert (Value(ni) + nf).data == 5.0
    assert (nf + Value(ni)).data == 5.0
    assert (Value(ni) * nf).data == 6.0
    assert (nf * Value(ni)).data == 6.0
    assert (Value(nf) - ni).data == 1.0
    assert (ni - Value(nf)).data == -1.0
    assert (Value(nf) / ni).data == 1.5
    assert (ni / Value(nf)).data == 2.0 / 3.0


def test_deep_graph_backward():
    x = Value(1.0)
    y = x
    depth = 1500
    for _ in range(depth):
        y = y + 1.0
    y.backward()
    assert y.data == 1.0 + depth
    assert x.grad == 1.0


def test_nn_modules():
    n_relu = Neuron(2, nonlin=True)
    n_lin = Neuron(2, nonlin=False)
    assert repr(n_relu) == "ReLU Neuron(2)"
    assert repr(n_lin) == "Linear Neuron(2)"
    assert len(n_relu.parameters()) == 3

    y = n_lin([Value(1.0), Value(-2.0)])
    y.backward()
    assert any(p.grad != 0.0 for p in n_lin.parameters())
    n_lin.zero_grad()
    assert all(p.grad == 0.0 and isinstance(p.grad, float) for p in n_lin.parameters())

    # Scalar / numpy array input to Neuron
    assert isinstance(Neuron(1)(Value(2.0)), Value)
    assert isinstance(Neuron(2)(np.array([1.0, 2.0])), Value)

    # Layer
    layer = Layer(2, 3)
    out = layer([Value(1.0), Value(2.0)])
    assert len(out) == 3

    # MLP with 1-neuron hidden layer (previously crashed with TypeError)
    mlp_narrow = MLP(2, [1, 2])
    out = mlp_narrow([Value(1.0), Value(-1.0)])
    assert isinstance(out, list) and len(out) == 2

    # Short gradient descent step lowers loss
    model = MLP(2, [4, 1])
    x = [Value(1.0), Value(-2.0)]
    target = Value(1.0)

    def step():
        pred = model(x)
        loss = (pred - target) ** 2
        model.zero_grad()
        loss.backward()
        return loss.data

    loss0 = step()
    for p in model.parameters():
        p.data -= 0.01 * p.grad
    loss1 = step()
    assert loss1 < loss0
