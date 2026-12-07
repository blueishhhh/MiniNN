import numpy as np

class MSE:
    def forward(self, y, t):
        self.y, self.t = y, t
        return 0.5*np.mean((y-t)**2)

    def backward(self, dout=1):
        dx = (self.y-self.t)/self.t.shape[0]
        return dx*dout


class CrossEntropy:
    def forward(self, y, t):
        self.y, self.t = y, t
        if t.size == y.size:
            t = t.argmax(axis=1)
        batch = y.shape[0]
        return -np.sum(np.log(y[np.arange(batch), t]+1e-7))/batch

    def backward(self, dout=1):
        batch = self.t.shape[0]
        dx = self.y.copy()
        if self.t.size == self.y.size:
            dx = (self.y-self.t)/batch
        else:
            dx[np.arange(batch), self.t] -= 1
            dx /= batch
        return dx*dout


class SoftmaxWithLoss:
    def forward(self, x, t):
        self.x, self.t = x, t
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        self.y = exp_x/np.sum(exp_x, axis=1, keepdims=True)
        if t.size == self.y.size:
            t = t.argmax(axis=1)
        batch = x.shape[0]
        return -np.sum(np.log(self.y[np.arange(batch), t]+1e-7))/batch

    def backward(self, dout=1):
        batch = self.t.shape[0]
        dx = self.y.copy()
        if self.t.size == self.y.size:
            dx = (self.y-self.t)/batch
        else:
            dx[np.arange(batch), self.t] -= 1
            dx /= batch
        return dx*dout
