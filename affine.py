import numpy as np
from baseLayer import Layer

class Linear(Layer):
    def __init__(self, input_dim, output_dim, weight_init_std='he'):
        super().__init__()

        if weight_init_std == 'he':
            scale = np.sqrt(2.0 / input_dim)
        elif weight_init_std == 'xavier':
            scale = np.sqrt(1.0 / input_dim)
        else:
            scale = 0.01

        self.params['W'] = scale * np.random.randn(input_dim, output_dim)
        self.params['b'] = np.zeros(output_dim)
        self.x = None
        self.original_x_shape = None

    def forward(self, x, train_flg=True):
        self.original_x_shape = x.shape
        x = x.reshape(x.shape[0], -1)
        self.x = x
        return np.dot(x, self.params['W']) + self.params['b']

    def backward(self, dout):
        dx = np.dot(dout, self.params['W'].T)
        self.grads['W'] = np.dot(self.x.T, dout)
        self.grads['b'] = np.sum(dout, axis=0)
        return dx.reshape(*self.original_x_shape)
