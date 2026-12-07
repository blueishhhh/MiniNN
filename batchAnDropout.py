import numpy as np
from baseLayer import Layer

class BatchNormalization(Layer):
    def __init__(self, D, momentum=0.9):
        super().__init__()
        self.params['gamma'] = np.ones(D)
        self.params['beta'] = np.zeros(D)
        self.momentum = momentum
        self.running_mean = np.zeros(D)
        self.running_var = np.zeros(D)
        self.cache = None

    def forward(self, x, train_flg=True):
        if train_flg:
            mu = x.mean(axis=0)
            var = x.var(axis=0)
            std = np.sqrt(var + 1e-7)
            xn = (x - mu) / std
            self.cache = (x, xn, mu, std)
            self.running_mean = self.momentum*self.running_mean + (1-self.momentum)*mu
            self.running_var = self.momentum*self.running_var + (1-self.momentum)*var
        else:
            xn = (x - self.running_mean)/np.sqrt(self.running_var+1e-7)
        return self.params['gamma']*xn + self.params['beta']

    def backward(self, dout):
        x, xn, mu, std = self.cache
        N = x.shape[0]
        self.grads['gamma'] = np.sum(dout*xn, axis=0)
        self.grads['beta'] = np.sum(dout, axis=0)
        dxn = dout*self.params['gamma']
        dvar = np.sum(dxn*(x-mu)*-0.5*std**-3, axis=0)
        dmu = np.sum(dxn*-1/std, axis=0) + dvar*np.mean(-2*(x-mu), axis=0)
        dx = dxn/std + dvar*2*(x-mu)/N + dmu/N
        return dx


class Dropout(Layer):
    def __init__(self, drop_rate=0.5):
        super().__init__()
        self.drop_rate = drop_rate
        self.mask = None

    def forward(self, x, train_flg=True):
        if train_flg:
            self.mask = np.random.rand(*x.shape) > self.drop_rate
            return x*self.mask
        return x*(1.0-self.drop_rate)

    def backward(self, dout):
        return dout*self.mask
