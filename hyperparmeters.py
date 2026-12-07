from affine import Linear
from activation import ReLU, Sigmoid, Tanh
from batchAnDropout import BatchNormalization, Dropout
from losses import SoftmaxWithLoss
from optimizers import Adam,Adagrad,SGD,Momentum
from collections import OrderedDict
import numpy as np
from trainer import Trainer
from MyMiniNN import MyMiniNN
class HyperparameterTuning:
    def __init__(self, x_train, t_train, x_test, t_test):
        self.x_train = x_train
        self.t_train = t_train
        self.x_test = x_test
        self.t_test = t_test

    def search(self, learning_rates, batch_sizes, epochs=5):
        results = {}
        best_acc = -1
        best_params = None

        for lr in learning_rates:
            for bs in batch_sizes:
                print(f"\n--- Testing LR: {lr} | Batch Size: {bs} ---")

                network = MyMiniNN(weight_decay_lambda=0.1)
                network.add("layer1", Linear(self.x_train.shape[1], 100))
                network.add("bn1", BatchNormalization(100))
                network.add("relu1", ReLU())
                network.add("layer2", Linear(100, 10))

                trainer = Trainer(
                    network,
                    self.x_train, self.t_train,
                    self.x_test, self.t_test,
                    epochs=epochs,
                    mini_batch_size=bs,
                    optimizer=Adam(lr=lr)  
                )
                trainer.train()

                acc = network.accuracy(self.x_test, self.t_test)
                results[(lr, bs)] = acc

                if acc > best_acc:
                    best_acc = acc
                    best_params = (lr, bs)

        print(f"\n[Search Finished] Best Accuracy: {best_acc:.4f} with LR={best_params[0]}, BS={best_params[1]}")
        return results, best_params
