import math

class Value:

    def __init__(self, data, _previous = (), _operation = '', label = ''):
        self.data = data
        self.grad = 0.0       
        self._backward = lambda: None # backward function 
        self._prev = set(_previous) # set of previous nodes
        self._op = _operation # operation with which this node came about
        self.label = label

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        
        def _backward():
            self.grad+=out.grad # gradients flow in addition
            other.grad+=out.grad
        out._backward = _backward

        return out
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data*other.data, (self, other), '*')

        def _backward():
            self.grad+=other.data*out.grad #local derivative * incoming derivative
            other.grad+=self.data*out.grad
        out._backward = _backward

        return out

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self**-1)
    
    def __radd__(self, other):
        return self+other
    
    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self+(-other)

    def __rsub__(self, other):
        return other + (-self)
    
    def __pow__(self, other):
        assert isinstance(other, (int, float))
        out = Value(self.data**other, (self,), 'pow')

        def _backward():
            self.grad += (other*self.data**(other-1)) * out.grad
        out._backward = _backward
        return out

    def relu(self): #activation functions
        out = Value(0 if self.data<0 else self.data, (self, ), 'relu')

        def _backward():
            self.grad += (out.data>0)*out.grad
        out._backward = _backward
        return out

    def sigmoid(self):
        out = Value(1/(1 + math.exp(-self.data)), (self,), "sigmoid")
        def _backward():
            self.grad+= (1 + math.exp(-self.data))**-2 * math.exp(-self.data)  * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")
        def _backward():
            self.grad += 1/self.data * out.grad
        out._backward = _backward
        return out
    
    #building out the graph and implementing the backward pass
    def backward(self):
        topo = []
        visited = set()
        def build_graph(node):
            if node not in visited:
                visited.add(node)
                for prev in node._prev:
                    build_graph(prev)
                topo.append(node)
        build_graph(self)

        self.grad = 1 #if its the last node, its grad is obviously 1
        for node in reversed(topo):
            node._backward()

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
