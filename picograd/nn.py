import random
from picograd.engine import Value

class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        return []
    
class Neuron(Module):
    def __init__(self, nin, linearity = True): #nin is number of inputs to that neuron
        self.w = [Value(random.uniform(-1,1), label = f"w{_}") for _ in range(nin)]
        self.b = Value(0)
        self.linearity = linearity

    def __call__(self, x): #dunder method for f(x)
        out = sum((wi*xi for wi,xi in zip(self.w, x)), self.b)
        return out.relu() if self.linearity else out
    
    def parameters(self):
        return self.w + [self.b]
    
    def __repr__(self):
        return f"{'ReLU ' if self.linearity else 'Linear'}Neuron({len(self.w)})"

class Layer(Module):
    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]
    
    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out
    
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]
    
    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"
    
class MLP(Module):

    def __init__(self, nin, nout): # model init like model = MLP(2, [5, 5, 1])
        sz = [nin] + nout
        self.layers = [Layer(sz[i], sz[i+1], linearity=(i!=len(nout)-1)) for i in range(len(nout))]
    
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"