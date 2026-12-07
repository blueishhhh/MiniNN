import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from affine import Linear
from activation import ReLU, Sigmoid, Tanh
from batchAnDropout import BatchNormalization, Dropout
from losses import SoftmaxWithLoss,CrossEntropy,MSE
from optimizers import Adam,Adagrad,SGD,Momentum
from collections import OrderedDict
import numpy as np
from trainer import Trainer
from MyMiniNN import MyMiniNN


def draw_flower_profile(features, feature_names):
    print("Flower Profile (Measurements):")
    for name, value in zip(feature_names, features):
        bar_length = int(value * 5)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        print(f"{name:<18}: {value:>4.1f} cm |{bar}|")

def interactive_iris():
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    encoder = OneHotEncoder(sparse_output=False)
    y_onehot = encoder.fit_transform(y.reshape(-1, 1))

    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)
    X_test_raw = X_test.copy()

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
    optimizer = optimizer_cls(lr=0.01)

    model = MyMiniNN(weight_decay_lambda=0.01, loss_fn=loss_fn)
    model.add("L1", Linear(4, 16, weight_init_std='he'))
    model.add("BN1", BatchNormalization(16))
    model.add("A1", act_cls())
    model.add("L2", Linear(16, 3, weight_init_std='xavier'))

    trainer = Trainer(model, X_train, y_train, X_test, y_test,
                      epochs=50, mini_batch_size=16, optimizer=optimizer)
    print("Training Iris Classifier...")
    trainer.train()

    print("\n" + "="*60)
    print("--- RANDOM VISUAL IRIS CLASSIFICATION ---")
    print("="*60)

    num_test_samples = X_test.shape[0]
    random_indices = np.random.choice(num_test_samples, 5, replace=False)
    for idx in random_indices:
        sample_std = X_test[idx:idx+1]
        raw_output = model.predict(sample_std, train_flg=False)
        prediction_idx = np.argmax(raw_output)
        actual_idx = np.argmax(y_test[idx])

        print(f"\n[SAMPLE ID: {idx}]")
        print(f"ACTUAL SPECIES:    {target_names[actual_idx].upper()}")
        print(f"MODEL PREDICTION:  {target_names[prediction_idx].upper()}")
        print("RESULT:            " + ("✅ CORRECT" if prediction_idx == actual_idx else "❌ INCORRECT"))
        draw_flower_profile(X_test_raw[idx], feature_names)
        print("-"*60)


if __name__ == "__main__":
    interactive_iris()
