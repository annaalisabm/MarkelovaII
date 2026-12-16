
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ------------------------------------------------------------
DATA_PATH = r"C:\Users\Alisa\PycharmProjects\pythonProject3\page-blocks.data"
PLOTS_DIR = "plots"
RANDOM_STATE = 42


# ============================================================
# 1. Загрузка данных
# ============================================================
def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Файл {path} не найден. Скачайте page-blocks.data с UCI и положите по этому пути."
        )

    # page-blocks.data: 10 признаков + метка класса, разделитель — пробелы, без заголовка
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    print("Форма файла:", df.shape)

    if df.shape[1] < 11:
        raise ValueError(f"Ожидалось 11 столбцов (10 признаков + класс), получено {df.shape[1]}")

    X = df.iloc[:, :10].astype(float).to_numpy()
    y = df.iloc[:, 10].astype(int).to_numpy()

    print("Классы:", np.unique(y))
    print("Распределение классов:")
    vals, cnts = np.unique(y, return_counts=True)
    for v, c in zip(vals, cnts):
        print(f"  класс {v}: {c} ({c / len(y) * 100:.1f}%)")

    return X, y


# ============================================================
# 2. Собственное разделение на train / val / test
# ============================================================
def my_train_val_test_split(X, y, val_size=0.15, test_size=0.15,
                            random_state=42, shuffle=True):
    """
    Ручное разделение выборки на train/val/test (без train_test_split).
    Возвращает X_tr, X_val, X_te, y_tr, y_val, y_te.
    """
    n = len(X)
    n_val = int(round(n * val_size))
    n_test = int(round(n * test_size))
    n_train = n - n_val - n_test

    idx = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(idx)

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    return (X[train_idx], X[val_idx], X[test_idx],
            y[train_idx], y[val_idx], y[test_idx])


# ============================================================
# 3. Масштабирование
# ============================================================
def scale_features(X_tr, X_val, X_te):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_te)
    return X_tr_s, X_val_s, X_te_s


# ============================================================
# 4. Обучение Perceptron и MLPClassifier
# ============================================================
def train_perceptron(X_tr, y_tr, X_te, y_te, X_val, y_val):
    print("\n=== Perceptron ===")
    clf = Perceptron(max_iter=1000, eta0=0.1, random_state=RANDOM_STATE)
    clf.fit(X_tr, y_tr)

    acc_tr = accuracy_score(y_tr, clf.predict(X_tr))
    acc_val = accuracy_score(y_val, clf.predict(X_val))
    acc_te = accuracy_score(y_te, clf.predict(X_te))
    f1_te = f1_score(y_te, clf.predict(X_te), average="macro")

    print(f"Train accuracy = {acc_tr:.4f}")
    print(f"Val   accuracy = {acc_val:.4f}")
    print(f"Test  accuracy = {acc_te:.4f}")
    print(f"Test  F1 macro = {f1_te:.4f}")
    print("\nClassification report (test):")
    print(classification_report(y_te, clf.predict(X_te), zero_division=0))
    return clf, acc_te


def train_mlp(X_tr, y_tr, X_val, y_val, X_te, y_te,
              hidden=(64, 32), lr=0.001, alpha=1e-4, solver="adam",
              max_iter=500):
    print(f"\n=== MLP: hidden={hidden}, lr={lr}, alpha={alpha}, solver={solver} ===")
    clf = MLPClassifier(
        hidden_layer_sizes=hidden,
        learning_rate_init=lr,
        alpha=alpha,
        solver=solver,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_tr, y_tr)

    acc_tr = accuracy_score(y_tr, clf.predict(X_tr))
    acc_val = accuracy_score(y_val, clf.predict(X_val))
    acc_te = accuracy_score(y_te, clf.predict(X_te))
    f1_te = f1_score(y_te, clf.predict(X_te), average="macro")

    print(f"Train accuracy = {acc_tr:.4f}")
    print(f"Val   accuracy = {acc_val:.4f}")
    print(f"Test  accuracy = {acc_te:.4f}")
    print(f"Test  F1 macro = {f1_te:.4f}")
    print(f"Итераций: {clf.n_iter_}, loss={clf.loss_:.4f}")
    print("\nClassification report (test):")
    print(classification_report(y_te, clf.predict(X_te), zero_division=0))
    return clf, acc_te


# ============================================================
# 5. Эксперименты
# ============================================================
def experiment_learning_rate(X_tr, y_tr, X_val, y_val, X_te, y_te,
                             lrs=None):
    if lrs is None:
        lrs = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]

    acc_tr_list, acc_val_list, acc_te_list = [], [], []
    for lr in lrs:
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=lr,
                            alpha=1e-4, solver="adam", max_iter=500,
                            random_state=RANDOM_STATE)
        clf.fit(X_tr, y_tr)
        acc_tr_list.append(accuracy_score(y_tr, clf.predict(X_tr)))
        acc_val_list.append(accuracy_score(y_val, clf.predict(X_val)))
        acc_te_list.append(accuracy_score(y_te, clf.predict(X_te)))
        print(f"lr={lr}: train={acc_tr_list[-1]:.4f}, "
              f"val={acc_val_list[-1]:.4f}, test={acc_te_list[-1]:.4f}")

    best_idx = int(np.argmax(acc_val_list))
    print(f"Лучший learning_rate по val: {lrs[best_idx]} "
          f"(val={acc_val_list[best_idx]:.4f}, test={acc_te_list[best_idx]:.4f})")

    plt.figure(figsize=(8, 5))
    plt.semilogx(lrs, acc_tr_list, "o-", label="Train")
    plt.semilogx(lrs, acc_val_list, "s-", label="Validation")
    plt.semilogx(lrs, acc_te_list, "^-", label="Test")
    plt.axvline(lrs[best_idx], color="red", linestyle="--",
                label=f"best lr={lrs[best_idx]}")
    plt.xlabel("learning_rate_init (лог. шкала)")
    plt.ylabel("Accuracy")
    plt.title("MLP: точность от learning rate")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "mlp_accuracy_vs_lr.png"), dpi=120)
    plt.close()

    return lrs, acc_tr_list, acc_val_list, acc_te_list, lrs[best_idx]


def experiment_alpha(X_tr, y_tr, X_val, y_val, X_te, y_te,
                     lr=0.001, alphas=None):
    if alphas is None:
        alphas = np.logspace(-6, 1, 15)

    acc_tr_list, acc_val_list, acc_te_list = [], [], []
    for a in alphas:
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=lr,
                            alpha=a, solver="adam", max_iter=500,
                            random_state=RANDOM_STATE)
        clf.fit(X_tr, y_tr)
        acc_tr_list.append(accuracy_score(y_tr, clf.predict(X_tr)))
        acc_val_list.append(accuracy_score(y_val, clf.predict(X_val)))
        acc_te_list.append(accuracy_score(y_te, clf.predict(X_te)))
        print(f"alpha={a:.2e}: train={acc_tr_list[-1]:.4f}, "
              f"val={acc_val_list[-1]:.4f}, test={acc_te_list[-1]:.4f}")

    best_idx = int(np.argmax(acc_val_list))
    print(f"Лучший alpha по val: {alphas[best_idx]:.2e} "
          f"(val={acc_val_list[best_idx]:.4f}, test={acc_te_list[best_idx]:.4f})")

    plt.figure(figsize=(8, 5))
    plt.semilogx(alphas, acc_tr_list, "o-", label="Train")
    plt.semilogx(alphas, acc_val_list, "s-", label="Validation")
    plt.semilogx(alphas, acc_te_list, "^-", label="Test")
    plt.axvline(alphas[best_idx], color="red", linestyle="--",
                label=f"best alpha={alphas[best_idx]:.2e}")
    plt.xlabel("alpha (лог. шкала)")
    plt.ylabel("Accuracy")
    plt.title("MLP: точность от коэффициента регуляризации")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "mlp_accuracy_vs_alpha.png"), dpi=120)
    plt.close()

    return alphas, acc_tr_list, acc_val_list, acc_te_list, alphas[best_idx]


def experiment_solver(X_tr, y_tr, X_val, y_val, X_te, y_te,
                      lr=0.001, alpha=1e-4):
    solvers = ["lbfgs", "sgd", "adam"]
    results = {}
    print("\n=== Сравнение оптимизаторов (solver) ===")
    for s in solvers:
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=lr,
                            alpha=alpha, solver=s, max_iter=500,
                            random_state=RANDOM_STATE)
        clf.fit(X_tr, y_tr)
        acc_tr = accuracy_score(y_tr, clf.predict(X_tr))
        acc_val = accuracy_score(y_val, clf.predict(X_val))
        acc_te = accuracy_score(y_te, clf.predict(X_te))
        results[s] = (acc_tr, acc_val, acc_te, clf.n_iter_, clf.loss_)
        print(f"solver={s}: train={acc_tr:.4f}, val={acc_val:.4f}, "
              f"test={acc_te:.4f}, iter={clf.n_iter_}, loss={clf.loss_:.4f}")

    plt.figure(figsize=(8, 5))
    x = np.arange(len(solvers))
    w = 0.25
    plt.bar(x - w, [results[s][0] for s in solvers], width=w, label="Train")
    plt.bar(x, [results[s][1] for s in solvers], width=w, label="Validation")
    plt.bar(x + w, [results[s][2] for s in solvers], width=w, label="Test")
    plt.xticks(x, solvers)
    plt.ylabel("Accuracy")
    plt.title("MLP: точность для разных solver")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "mlp_accuracy_vs_solver.png"), dpi=120)
    plt.close()

    best = max(results, key=lambda s: results[s][1])
    print(f"Лучший solver по val: {best}")
    return results, best


# ============================================================
# main
# ============================================================
def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("Загрузка данных...")
    X, y = load_data()
    print(f"Выборка: {X.shape[0]} объектов, {X.shape[1]} признаков")

    # Собственное разделение train/val/test
    X_tr, X_val, X_te, y_tr, y_val, y_te = my_train_val_test_split(
        X, y, val_size=0.15, test_size=0.15, random_state=RANDOM_STATE
    )
    print(f"Train: {X_tr.shape[0]}, Val: {X_val.shape[0]}, Test: {X_te.shape[0]}")

    # Масштабирование
    X_tr, X_val, X_te = scale_features(X_tr, X_val, X_te)

    # 1. Perceptron
    train_perceptron(X_tr, y_tr, X_te, y_te, X_val, y_val)

    # 2. MLPClassifier (базовая модель)
    train_mlp(X_tr, y_tr, X_val, y_val, X_te, y_te)

    # 3. Эксперимент: learning rate
    print("\n=== Эксперимент: learning rate ===")
    experiment_learning_rate(X_tr, y_tr, X_val, y_val, X_te, y_te)

    # 4. Эксперимент: alpha (регуляризация)
    print("\n=== Эксперимент: alpha (L2) ===")
    experiment_alpha(X_tr, y_tr, X_val, y_val, X_te, y_te, lr=0.001)

    # 5. Эксперимент: solver
    print("\n=== Эксперимент: solver ===")
    experiment_solver(X_tr, y_tr, X_val, y_val, X_te, y_te)

    print(f"\nГрафики сохранены в '{PLOTS_DIR}/': "
          f"mlp_accuracy_vs_lr.png, mlp_accuracy_vs_alpha.png, mlp_accuracy_vs_solver.png")


if __name__ == "__main__":
    main()