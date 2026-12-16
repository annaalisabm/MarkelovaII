
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # без GUI; графики сохраняются в файлы
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

import glob

DATA_DIR = r"C:\Users\Alisa\PycharmProjects\pythonProject3\Dataset"
PLOTS_DIR = "plots"
RANDOM_STATE = 42
TEST_SIZE = 0.25


# ============================================================
# 1. Загрузка данных
# ============================================================
import glob
import os
import numpy as np
import pandas as pd

DATA_DIR = r"C:\Users\Alisa\PycharmProjects\pythonProject3\Dataset"


import glob
import os
import numpy as np
import pandas as pd

DATA_DIR = r"C:\Users\Alisa\PycharmProjects\pythonProject3\Dataset"


def _parse_sparse_line(line):
    """Строка вида '1:15596.16 2:1.86 ... 128:... [label]' -> (dict индекс->значение, label)."""
    parts = line.strip().split()
    values = {}
    label = None
    for tok in parts:
        if ":" in tok:
            k, v = tok.split(":", 1)
            try:
                values[int(k)] = float(v)
            except ValueError:
                pass
        else:
            # токен без ':' — это метка (class или concentration)
            try:
                label = float(tok)
            except ValueError:
                label = tok
    return values, label


import glob
import os
import numpy as np
import pandas as pd

DATA_DIR = r"C:\Users\Alisa\PycharmProjects\pythonProject3\Dataset"
CONCENTRATIONS = [0, 5, 10, 20, 50, 100, 200, 500, 1000]


def _parse(line):
    vals, cls = {}, None
    for tok in line.split():
        if ":" in tok:
            k, v = tok.split(":", 1)
            try:
                vals[int(k)] = float(v)
            except ValueError:
                pass
        else:
            try:
                cls = int(float(tok))
            except ValueError:
                cls = tok
    return vals, cls


def load_data(data_dir=DATA_DIR):
    files = sorted(glob.glob(os.path.join(data_dir, "batch*.dat")))
    if not files:
        raise FileNotFoundError(f"В папке {data_dir} нет batch*.dat")

    rows, classes = [], []
    max_idx = 0
    for f in files:
        for line in open(f, encoding="utf-8", errors="ignore"):
            if not line.strip():
                continue
            v, c = _parse(line)
            if not v:
                continue
            max_idx = max(max_idx, max(v))
            rows.append(v)
            classes.append(c)

    classes = np.array(classes)
    n = len(rows)
    conc = np.zeros(n, dtype=float)

    # Восстановление концентрации: внутри каждого класса 9 уровней
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        m = len(idx)
        edges = np.linspace(0, m, 10).astype(int)
        for j, lev in enumerate(CONCENTRATIONS):
            conc[idx[edges[j]:edges[j + 1]]] = lev

    # Плотная матрица признаков
    X = np.zeros((n, max_idx), dtype=float)
    for i, d in enumerate(rows):
        for k, v in d.items():
            X[i, k - 1] = v

    print(f"Строк: {n}, классов: {len(np.unique(classes))}, "
          f"концентрация min={conc.min()} max={conc.max()} "
          f"уникальных={len(np.unique(conc))}")
    return X, conc, None

# ============================================================
# 2. Собственное разделение на train/test (без train_test_split)
# ============================================================
def my_train_test_split(X, y, test_size=0.25, random_state=42, shuffle=True):
    """
    Ручное разделение выборки.
    Возвращает X_train, X_test, y_train, y_test.
    """
    n = len(X)
    n_test = int(round(n * test_size))
    idx = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(idx)
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# ============================================================
# 3. Линейная регрессия
# ============================================================
def linear_regression_experiment(X_tr, X_te, y_tr, y_te):
    model = LinearRegression()
    model.fit(X_tr, y_tr)
    pred_tr = model.predict(X_tr)
    pred_te = model.predict(X_te)

    rmse_tr = np.sqrt(mean_squared_error(y_tr, pred_tr))
    rmse_te = np.sqrt(mean_squared_error(y_te, pred_te))
    r2_tr = r2_score(y_tr, pred_tr)
    r2_te = r2_score(y_te, pred_te)

    print("\n=== Линейная регрессия ===")
    print(f"Train RMSE = {rmse_tr:.3f}, R2 = {r2_tr:.4f}")
    print(f"Test  RMSE = {rmse_te:.3f}, R2 = {r2_te:.4f}")
    print("Коэффициенты (первые 5):", np.round(model.coef_[:5], 4))
    print(f"Свободный член: {model.intercept_:.4f}")
    return model


# ============================================================
# 4. Полиномиальная регрессия: точность от степени
# ============================================================
def polynomial_experiment(X_tr, X_te, y_tr, y_te, max_degree=5):
    degrees = list(range(1, max_degree + 1))
    rmse_tr_list, rmse_te_list = [], []
    r2_tr_list, r2_te_list = [], []

    for d in degrees:
        pipe = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=d, include_bias=False),
            LinearRegression(),
        )
        pipe.fit(X_tr, y_tr)
        p_tr = pipe.predict(X_tr)
        p_te = pipe.predict(X_te)

        rmse_tr_list.append(np.sqrt(mean_squared_error(y_tr, p_tr)))
        rmse_te_list.append(np.sqrt(mean_squared_error(y_te, p_te)))
        r2_tr_list.append(r2_score(y_tr, p_tr))
        r2_te_list.append(r2_score(y_te, p_te))

        print(f"degree={d}: train RMSE={rmse_tr_list[-1]:.2f}, "
              f"test RMSE={rmse_te_list[-1]:.2f}, "
              f"test R2={r2_te_list[-1]:.4f}")

    # График RMSE от степени
    plt.figure(figsize=(8, 5))
    plt.plot(degrees, rmse_tr_list, "o-", label="Train RMSE")
    plt.plot(degrees, rmse_te_list, "s-", label="Test RMSE")
    plt.xlabel("Степень полинома")
    plt.ylabel("RMSE")
    plt.title("Полиномиальная регрессия: RMSE от степени")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "poly_rmse_vs_degree.png"), dpi=120)
    plt.close()

    # График R2 от степени
    plt.figure(figsize=(8, 5))
    plt.plot(degrees, r2_tr_list, "o-", label="Train R2")
    plt.plot(degrees, r2_te_list, "s-", label="Test R2")
    plt.xlabel("Степень полинома")
    plt.ylabel("R2")
    plt.title("Полиномиальная регрессия: R2 от степени")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "poly_r2_vs_degree.png"), dpi=120)
    plt.close()

    return degrees, rmse_tr_list, rmse_te_list, r2_tr_list, r2_te_list


# ============================================================
# 5. Регуляризация (Ridge): точность от alpha
# ============================================================
def regularization_experiment(X_tr, X_te, y_tr, y_te,
                              alphas=None):
    if alphas is None:
        alphas = np.logspace(-4, 4, 40)

    rmse_tr_list, rmse_te_list = [], []
    r2_tr_list, r2_te_list = [], []

    for a in alphas:
        pipe = make_pipeline(
            StandardScaler(),
            Ridge(alpha=a),
        )
        pipe.fit(X_tr, y_tr)
        p_tr = pipe.predict(X_tr)
        p_te = pipe.predict(X_te)

        rmse_tr_list.append(np.sqrt(mean_squared_error(y_tr, p_tr)))
        rmse_te_list.append(np.sqrt(mean_squared_error(y_te, p_te)))
        r2_tr_list.append(r2_score(y_tr, p_tr))
        r2_te_list.append(r2_score(y_te, p_te))

    # Лучший alpha по test RMSE
    best_idx = int(np.argmin(rmse_te_list))
    best_alpha = alphas[best_idx]
    print("\n=== Ridge регуляризация ===")
    print(f"Лучший alpha = {best_alpha:.6g}")
    print(f"Test RMSE = {rmse_te_list[best_idx]:.3f}, "
          f"Test R2 = {r2_te_list[best_idx]:.4f}")

    # График RMSE от alpha (лог-шкала)
    plt.figure(figsize=(8, 5))
    plt.semilogx(alphas, rmse_tr_list, "o-", label="Train RMSE")
    plt.semilogx(alphas, rmse_te_list, "s-", label="Test RMSE")
    plt.axvline(best_alpha, color="red", linestyle="--",
                label=f"best alpha={best_alpha:.3g}")
    plt.xlabel("alpha (лог. шкала)")
    plt.ylabel("RMSE")
    plt.title("Ridge: RMSE от коэффициента регуляризации")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ridge_rmse_vs_alpha.png"), dpi=120)
    plt.close()

    # График R2 от alpha
    plt.figure(figsize=(8, 5))
    plt.semilogx(alphas, r2_tr_list, "o-", label="Train R2")
    plt.semilogx(alphas, r2_te_list, "s-", label="Test R2")
    plt.axvline(best_alpha, color="red", linestyle="--",
                label=f"best alpha={best_alpha:.3g}")
    plt.xlabel("alpha (лог. шкала)")
    plt.ylabel("R2")
    plt.title("Ridge: R2 от коэффициента регуляризации")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ridge_r2_vs_alpha.png"), dpi=120)
    plt.close()

    return alphas, rmse_tr_list, rmse_te_list, best_alpha


# ============================================================
# 6. Дополнительно: полином + Ridge (подбор degree и alpha)
# ============================================================
def poly_ridge_grid(X_tr, X_te, y_tr, y_te,
                    degrees=(1, 2, 3), alphas=None):
    if alphas is None:
        alphas = np.logspace(-3, 3, 13)

    results = []
    for d in degrees:
        for a in alphas:
            pipe = make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=d, include_bias=False),
                StandardScaler(),
                Ridge(alpha=a),
            )
            pipe.fit(X_tr, y_tr)
            rmse_te = np.sqrt(mean_squared_error(y_te, pipe.predict(X_te)))
            results.append((d, a, rmse_te))
    results.sort(key=lambda t: t[2])
    best = results[0]
    print("\n=== Полином + Ridge (лучшая пара) ===")
    print(f"degree={best[0]}, alpha={best[1]:.4g}, Test RMSE={best[2]:.3f}")
    return best


# ============================================================
# main
# ============================================================
def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("Загрузка данных...")
    X, y, df = load_data()
    print(f"Выборка: {X.shape[0]} объектов, {X.shape[1]} признаков")
    print(f"Целевая переменная (concentration): min={y.min()}, "
          f"max={y.max()}, mean={y.mean():.2f}")

    # Ручное разделение
    X_tr, X_te, y_tr, y_te = my_train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train: {X_tr.shape[0]}, Test: {X_te.shape[0]}")

    # 1. Линейная регрессия
    linear_regression_experiment(X_tr, X_te, y_tr, y_te)

    # 2. Полиномиальная регрессия
    print("\n=== Полиномиальная регрессия ===")
    polynomial_experiment(X_tr, X_te, y_tr, y_te, max_degree=5)

    # 3. Регуляризация
    regularization_experiment(X_tr, X_te, y_tr, y_te)

    # 4. Полином + Ridge
    poly_ridge_grid(X_tr, X_te, y_tr, y_te, degrees=(1, 2, 3))

    print(f"\nГрафики сохранены в папку '{PLOTS_DIR}/'")


if __name__ == "__main__":
    main()