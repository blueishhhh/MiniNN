from affine import Linear
from activation import ReLU, Sigmoid, Tanh
from batchAnDropout import BatchNormalization, Dropout
from losses import SoftmaxWithLoss
from optimizers import Adam,Adagrad,SGD,Momentum
from collections import OrderedDict
import numpy as np

class MyMiniNN:
    def __init__(self, weight_decay_lambda=0, loss_fn=None):
        self.layers = OrderedDict()
        self.params = {}
        self.last_layer = loss_fn if loss_fn is not None else SoftmaxWithLoss()
        self.weight_decay_lambda = weight_decay_lambda

    def add(self, name, layer):
        self.layers[name] = layer
        if hasattr(layer, 'params'):
            for key, val in layer.params.items():
                self.params[name + '_' + key] = val

    def predict(self, x, train_flg=False):
        for layer in self.layers.values():
            if isinstance(layer, (Dropout, BatchNormalization)):
                x = layer.forward(x, train_flg)
            else:
                x = layer.forward(x)
        return x

    def loss(self, x, t, train_flg=True):
        y = self.predict(x, train_flg)
        weight_decay = 0
        for name, layer in self.layers.items():
            if hasattr(layer, 'params') and 'W' in layer.params:
                W = layer.params['W']
                weight_decay += 0.5*self.weight_decay_lambda*np.sum(W**2)
        return self.last_layer.forward(y, t) + weight_decay

    def gradient(self, x, t):
        self.loss(x, t, train_flg=True)
        dout = self.last_layer.backward(1)
        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)
        grads = {}
        for name, layer in self.layers.items():
            if hasattr(layer, 'grads'):
                for key, val in layer.grads.items():
                    if key == 'W':
                        grads[name+'_'+key] = val + self.weight_decay_lambda*layer.params[key]
                    else:
                        grads[name+'_'+key] = val
        return grads

    def accuracy(self, x, t):
        y = self.predict(x, train_flg=False)
        y = np.argmax(y, axis=1)
        if t.ndim != 1: t = np.argmax(t, axis=1)
        return np.sum(y==t)/float(x.shape[0])
