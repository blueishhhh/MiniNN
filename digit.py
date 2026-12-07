import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from affine import Linear
from activation import ReLU, Sigmoid, Tanh
from batchAnDropout import BatchNormalization, Dropout
from losses import SoftmaxWithLoss,CrossEntropy,MSE
from optimizers import Adam,Adagrad,SGD,Momentum
import numpy as np
from trainer import Trainer
from MyMiniNN import MyMiniNN

def interactive_digits():
    digits = load_digits()
    X, y = digits.data, digits.target
    encoder = OneHotEncoder(sparse_output=False)
    y_onehot = encoder.fit_transform(y.reshape(-1, 1))

    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)
    raw_images = X_test.copy()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Choose optimizer: 1) SGD 2) Momentum 3) Adam 4) Adagrad")
    opt_choice = input("Optimizer [default Adam]: ").strip()
    optimizer_map = {'1': SGD, '2': Momentum, '3': Adam, '4': Adagrad}
    optimizer_cls = optimizer_map.get(opt_choice, Adam)

    print("Choose loss function: 1) CrossEntropy 2) MSE 3) Softmax")
    loss_choice = input("Loss [default CrossEntropy]: ").strip()
    loss_map = {'1': CrossEntropy, '2': MSE,'3':SoftmaxWithLoss}
    loss_cls = loss_map.get(loss_choice, CrossEntropy)

    print("Choose activation function for hidden layers: 1) ReLU 2) Sigmoid 3) Tanh")
    act_choice = input("Activation [default ReLU]: ").strip()
    act_map = {'1': ReLU, '2': Sigmoid, '3': Tanh}
    act_cls = act_map.get(act_choice, ReLU)

    loss_fn = loss_cls()
    optimizer = optimizer_cls(lr=0.001)

    model = MyMiniNN(weight_decay_lambda=0.1, loss_fn=loss_fn)
    model.add("L1", Linear(64, 50, weight_init_std='he'))
    model.add("BN1", BatchNormalization(50))
    model.add("A1", act_cls())
    model.add("L2", Linear(50, 30, weight_init_std='he'))
    model.add("A2", act_cls())
    model.add("L3", Linear(30, 10, weight_init_std='xavier'))

    trainer = Trainer(model, X_train, y_train, X_test, y_test,
                      epochs=30, mini_batch_size=32, optimizer=optimizer)
    print("Training Digit Classifier...")
    trainer.train()

    print("\n--- Visualizing Predictions ---")
    indices = np.random.choice(len(X_test), 5)
    for idx in indices:
        sample = X_test[idx:idx+1]
        raw_output = model.predict(sample, train_flg=False)
        prediction = np.argmax(raw_output)
        actual = np.argmax(y_test[idx])
        print(f"\nModel Prediction: {prediction}")
        print(f"Actual Label:     {actual}")
        img_data = raw_images[idx].reshape(8, 8)
        for row in img_data:
            line = "".join([" # " if val > 0 else " . " for val in row])
            print(line)


if __name__ == "__main__":
    interactive_digits()
