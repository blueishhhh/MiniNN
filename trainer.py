import numpy as np
from MyMiniNN import MyMiniNN

class Trainer:
    def __init__(self, network: MyMiniNN, x_train, t_train, x_test, t_test,
                 epochs=10, mini_batch_size=100, optimizer=None):
        self.network = network
        self.x_train, self.t_train = x_train, t_train
        self.x_test, self.t_test = x_test, t_test
        self.epochs = epochs
        self.batch_size = mini_batch_size
        self.optimizer = optimizer  

    def train(self):
        train_size = self.x_train.shape[0]
        iter_per_epoch = max(train_size // self.batch_size, 1)

        for epoch in range(self.epochs):
            for _ in range(iter_per_epoch):
                batch_mask = np.random.choice(train_size, self.batch_size)
                x_batch = self.x_train[batch_mask]
                t_batch = self.t_train[batch_mask]

                grads = self.network.gradient(x_batch, t_batch)
                self.optimizer.update(self.network.params, grads)

            train_acc = self.network.accuracy(self.x_train, self.t_train)
            test_acc = self.network.accuracy(self.x_test, self.t_test)
            print(f"Epoch {epoch+1}: Train Acc {train_acc:.4f}, Test Acc {test_acc:.4f}")
