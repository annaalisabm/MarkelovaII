import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    accuracy_score, f1_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

BASE_DIR = r"C:\Users\Alisa\PycharmProjects\pythonProject3"
PLOTS_DIR = os.path.join(BASE_DIR, "plots_uji")
RANDOM_STATE = 42
TOP_K_WAPS = 150          # число наиболее информативных WAP
MISSING_RSS = 100.0       # значение "нет сигнала" в UJIIndoorLoc
REPLACE_RSS = -110.0      # чем заменяем


# ==================================================================
# 1. Поиск и загрузка данных
# ==================================================================
def find_files():
    candidates_train = [
        os.path.join(BASE_DIR, "trainingData.csv"),
        os.path.join(BASE_DIR, "UJIIndoorLoc", "trainingData.csv"),
        os.path.join(BASE_DIR, "Dataset", "trainingData.csv"),
    ]
    candidates_val = [
        os.path.join(BASE_DIR, "validationData.csv"),
        os.path.join(BASE_DIR, "UJIIndoorLoc", "validationData.csv"),
        os.path.join(BASE_DIR, "Dataset", "validationData.csv"),
    ]
    train_path = next((p for p in candidates_train if os.path.isfile(p)), None)
    val_path = next((p for p in candidates_val if os.path.isfile(p)), None)

    if train_path is None:
        # вариант, если лежит один объединённый файл
        for name in ("UJIIndoorLoc.csv", "uji_data.csv"):
            p = os.path.join(BASE_DIR, name)
            if os.path.isfile(p):
                train_path = p
                break

    if train_path is None:
        raise FileNotFoundError(
            "Не найден trainingData.csv (UJIIndoorLoc). "
            f"Положите файлы в {BASE_DIR} или в папку UJIIndoorLoc."
        )
    return train_path, val_path


def manual_split(df, val_size=0.15, test_size=0.15, random_state=42):
    """Ручное разделение на train/val/test (без train_test_split)."""
    n = len(df)
    n_val = int(round(n * val_size))
    n_test = int(round(n * test_size))
    n_train = n - n_val - n_test
    idx = np.arange(n)
    rng = np.random.default_rng(random_state)
    rng.shuffle(idx)
    tr = df.iloc[idx[:n_train]].reset_index(drop=True)
    va = df.iloc[idx[n_train:n_train + n_val]].reset_index(drop=True)
    te = df.iloc[idx[n_train + n_val:]].reset_index(drop=True)
    return tr, va, te


def load_data():
    train_path, val_path = find_files()
    print("train:", train_path)
    print("val  :", val_path)
    df_train = pd.read_csv(train_path)
    print("trainingData shape:", df_train.shape)

    if val_path is not None:
        df_val = pd.read_csv(val_path)
        print("validationData shape:", df_val.shape)
        df_test = None
    else:
        df_train, df_val, df_test = manual_split(df_train)
        print("Использовано ручное разделение:",
              df_train.shape, df_val.shape, df_test.shape)

    return df_train, df_val, df_test


# ==================================================================
# 2. Предобработка
# ==================================================================
def get_wap_columns(df):
    waps = [c for c in df.columns if str(c).upper().startswith("WAP")]
    if not waps:
        waps = [c for c in df.columns if c.isdigit()]
    return waps


def preprocess(df_train, df_val, df_test):
    wap_cols = get_wap_columns(df_train)
    print("Число WAP-столбцов:", len(wap_cols))

    def clean(df):
        X = df[wap_cols].copy().astype(float)
        # замена 100 -> -110
        X = X.replace(MISSING_RSS, REPLACE_RSS)
        # на всякий случай NaN -> -110
        X = X.fillna(REPLACE_RSS)
        return X

    X_tr = clean(df_train)
    X_va = clean(df_val)
    X_te = clean(df_test) if df_test is not None else None

    # убираем нулевые по дисперсии WAP (по train)
    variances = X_tr.var()
    active = variances[variances > 0].index.tolist()
    print("Активных WAP:", len(active))

    # отбор TOP_K_WAPS по дисперсии
    active_sorted = sorted(active, key=lambda c: variances[c], reverse=True)
    selected = active_sorted[:TOP_K_WAPS]
    print("Отобрано WAP:", len(selected))

    X_tr = X_tr[selected]
    X_va = X_va[selected]
    if X_te is not None:
        X_te = X_te[selected]

    scaler_x = StandardScaler()
    X_tr_s = scaler_x.fit_transform(X_tr)
    X_va_s = scaler_x.transform(X_va)
    X_te_s = scaler_x.transform(X_te) if X_te is not None else None

    return X_tr_s, X_va_s, X_te_s, df_train, df_val, df_test


# ==================================================================
# 3. Регрессия координат
# ==================================================================
def regress_coords(X_tr, X_va, y_tr, y_va, hidden=(128, 64),
                   lr=0.001, alpha=1e-4, solver="adam", max_iter=200):
    scaler_y = StandardScaler()
    y_tr_s = scaler_y.fit_transform(y_tr)
    y_va_s = scaler_y.transform(y_va)

    mlp = MLPRegressor(
        hidden_layer_sizes=hidden,
        learning_rate_init=lr,
        alpha=alpha,
        solver=solver,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
        early_stopping=True,
    )
    mlp.fit(X_tr, y_tr_s)

    pred_tr = scaler_y.inverse_transform(mlp.predict(X_tr))
    pred_va = scaler_y.inverse_transform(mlp.predict(X_va))

    rmse_tr = np.sqrt(mean_squared_error(y_tr, pred_tr))
    rmse_va = np.sqrt(mean_squared_error(y_va, pred_va))
    mae_va = mean_absolute_error(y_va, pred_va)

    # 2D-ошибка
    err_va = np.sqrt(np.sum((y_va - pred_va) ** 2, axis=1))
    med_err = np.median(err_va)
    p90_err = np.percentile(err_va, 90)

    return {
        "model": mlp, "scaler_y": scaler_y,
        "pred_tr": pred_tr, "pred_va": pred_va,
        "rmse_tr": rmse_tr, "rmse_va": rmse_va, "mae_va": mae_va,
        "err_va": err_va, "median_err": med_err, "p90_err": p90_err,
    }


# ==================================================================
# 4. Классификация этажа и здания
# ==================================================================
def classify_target(X_tr, y_tr, X_va, y_va, hidden=(128, 64),
                    lr=0.001, alpha=1e-4, solver="adam", max_iter=300):
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden,
        learning_rate_init=lr,
        alpha=alpha,
        solver=solver,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
    )
    mlp.fit(X_tr, y_tr)
    pred_tr = mlp.predict(X_tr)
    pred_va = mlp.predict(X_va)

    acc_tr = accuracy_score(y_tr, pred_tr)
    acc_va = accuracy_score(y_va, pred_va)
    f1_va = f1_score(y_va, pred_va, average="macro")
    return mlp, pred_va, acc_tr, acc_va, f1_va


# ==================================================================
# 5. Подготовка данных движения
# ==================================================================
def build_movement_dataset(df):
    """
    Формирует последовательные пары записей одного пользователя:
    X_t (RSS) -> (dX, dY) = (x_{t+1}-x_t, y_{t+1}-y_t).
    """
    need = {"USERID", "TIMESTAMP", "LONGITUDE", "LATITUDE",
            "FLOOR", "BUILDINGID"}
    if not need.issubset(set(df.columns)):
        return None

    wap_cols = get_wap_columns(df)
    d = df.copy()
    d = d[d["USERID"] > 0]
    d = d.sort_values(["USERID", "TIMESTAMP"]).reset_index(drop=True)

    rss_rows, dx_rows, dy_rows, dist_rows, move_cls = [], [], [], [], []
    for uid, g in d.groupby("USERID"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            r1, r2 = g.iloc[i], g.iloc[i + 1]
            dt = r2["TIMESTAMP"] - r1["TIMESTAMP"]
            if dt <= 0 or dt > 600:
                continue
            dx = r2["LONGITUDE"] - r1["LONGITUDE"]
            dy = r2["LATITUDE"] - r1["LATITUDE"]
            dist = float(np.hypot(dx, dy))
            if dist > 50:
                continue
            if r1["FLOOR"] != r2["FLOOR"] or r1["BUILDINGID"] != r2["BUILDINGID"]:
                continue
            rss = r1[wap_cols].astype(float).replace(MISSING_RSS, REPLACE_RSS).fillna(REPLACE_RSS).to_numpy()
            rss_rows.append(rss)
            dx_rows.append(dx)
            dy_rows.append(dy)
            dist_rows.append(dist)
            move_cls.append(1 if dist > 1.0 else 0)

    if not rss_rows:
        return None

    X_move = np.vstack(rss_rows)
    dxy = np.column_stack([dx_rows, dy_rows])
    dist = np.array(dist_rows)
    move_cls = np.array(move_cls)

    return X_move, dxy, dist, move_cls


# ==================================================================
# 6. Эксперименты
# ==================================================================
def experiment_lr(X_tr, y_tr, X_va, y_va, y_floor_tr, y_floor_va):
    lrs = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    accs, rmses = [], []
    print("\n=== Эксперимент: learning rate ===")
    for lr in lrs:
        # классификация этажа
        _, _, acc_tr, acc_va, f1 = classify_target(
            X_tr, y_floor_tr, X_va, y_floor_va, lr=lr, max_iter=200
        )
        # регрессия координат
        res = regress_coords(X_tr, X_va, y_tr, y_va, lr=lr, max_iter=150)
        accs.append(acc_va)
        rmses.append(res["rmse_va"])
        print(f"lr={lr}: floor_acc={acc_va:.4f}, "
              f"coord_RMSE={res['rmse_va']:.2f} m")

    plt.figure(figsize=(8, 5))
    plt.semilogx(lrs, accs, "o-", label="Floor accuracy (val)")
    plt.xlabel("learning_rate_init (лог. шкала)")
    plt.ylabel("Accuracy")
    plt.title("Зависимость точности этажа от learning rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "uji_accuracy_vs_lr.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.semilogx(lrs, rmses, "s-", color="tab:red", label="Coord RMSE (val)")
    plt.xlabel("learning_rate_init (лог. шкала)")
    plt.ylabel("RMSE, м")
    plt.title("Зависимость ошибки координат от learning rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "uji_rmse_vs_lr.png"), dpi=150)
    plt.close()


def experiment_alpha(X_tr, y_tr, X_va, y_va, y_floor_tr, y_floor_va):
    alphas = np.logspace(-6, 0, 7)
    accs, rmses = [], []
    print("\n=== Эксперимент: alpha (L2) ===")
    for a in alphas:
        _, _, acc_tr, acc_va, f1 = classify_target(
            X_tr, y_floor_tr, X_va, y_floor_va, alpha=a, max_iter=200
        )
        res = regress_coords(X_tr, X_va, y_tr, y_va, alpha=a, max_iter=150)
        accs.append(acc_va)
        rmses.append(res["rmse_va"])
        print(f"alpha={a:.2e}: floor_acc={acc_va:.4f}, "
              f"coord_RMSE={res['rmse_va']:.2f} m")

    plt.figure(figsize=(8, 5))
    plt.semilogx(alphas, accs, "o-", label="Floor accuracy (val)")
    plt.xlabel("alpha (лог. шкала)")
    plt.ylabel("Accuracy")
    plt.title("Зависимость точности этажа от alpha")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "uji_accuracy_vs_alpha.png"), dpi=150)
    plt.close()


def experiment_solver(X_tr, y_floor_tr, X_va, y_floor_va):
    solvers = ["adam", "sgd", "lbfgs"]
    accs = []
    print("\n=== Эксперимент: solver ===")
    for s in solvers:
        _, _, acc_tr, acc_va, f1 = classify_target(
            X_tr, y_floor_tr, X_va, y_floor_va, solver=s, max_iter=200
        )
        accs.append(acc_va)
        print(f"solver={s}: floor_acc={acc_va:.4f}, F1_macro={f1:.4f}")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(solvers, accs, color="tab:green")
    plt.ylabel("Floor accuracy (val)")
    plt.title("Сравнение solver для классификации этажа")
    for b, v in zip(bars, accs):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.005,
                 f"{v:.3f}", ha="center")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "uji_accuracy_vs_solver.png"), dpi=150)
    plt.close()


# ==================================================================
# 7. Графики результатов
# ==================================================================
def plot_results(coord_res, y_va, y_floor_va, floor_pred):
    # true vs pred scatter
    plt.figure(figsize=(7, 7))
    plt.scatter(y_va[:, 0], y_va[:, 1], s=10, alpha=0.5, label="Истинные")
    plt.scatter(coord_res["pred_va"][:, 0], coord_res["pred_va"][:, 1],
                s=10, alpha=0.5, label="Предсказанные")
    plt.xlabel("LONGITUDE (м)")
    plt.ylabel("LATITUDE (м)")
    plt.title("Реальные и предсказанные координаты")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "uji_true_vs_pred_scatter.png"), dpi=150)
    plt.close()

    # CDF ошибки
    err = np.sort(coord_res["err_va"])
    cdf = np.arange(1, len(err) + 1) / len(err)
    plt.figure(figsize=(8, 5))
    plt.plot(err, cdf, color="tab:blue")
    plt.xlabel("Ошибка позиционирования, м")
    plt.ylabel("Доля объектов (CDF)")
    plt.title("CDF ошибки позиционирования (validation)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "uji_error_cdf.png"), dpi=150)
    plt.close()

    # confusion matrix этажа
    labels = np.unique(np.concatenate([y_floor_va, floor_pred]))
    cm = confusion_matrix(y_floor_va, floor_pred, labels=labels)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks(np.arange(len(labels)), labels)
    plt.yticks(np.arange(len(labels)), labels)
    plt.xlabel("Предсказанный этаж")
    plt.ylabel("Истинный этаж")
    plt.title("Матрица ошибок классификации этажей")
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="black" if cm[i, j] < cm.max() / 2 else "white")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "uji_floor_confusion.png"), dpi=150)
    plt.close()


# ==================================================================
# 8. Движение
# ==================================================================
def movement_experiment(df):
    print("\n=== Подготовка данных движения ===")
    built = build_movement_dataset(df)
    if built is None:
        print("Недостаточно данных пользователей для анализа движения.")
        return

    X_move, dxy, dist, move_cls = built
    print("Пар записей для движения:", X_move.shape[0],
          "признаков:", X_move.shape[1])

    # отбор WAP по дисперсии (те же активные)
    var = X_move.var(axis=0)
    keep = np.argsort(var)[::-1][:TOP_K_WAPS]
    X_move = X_move[:, keep]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_move)

    n = len(Xs)
    n_tr = int(0.7 * n)
    n_va = int(0.15 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(idx)
    tr_idx = idx[:n_tr]
    va_idx = idx[n_tr:n_tr + n_va]
    te_idx = idx[n_tr + n_va:]

    X_tr, X_va, X_te = Xs[tr_idx], Xs[va_idx], Xs[te_idx]
    dxy_tr, dxy_va, dxy_te = dxy[tr_idx], dxy[va_idx], dxy[te_idx]
    cls_tr, cls_va, cls_te = move_cls[tr_idx], move_cls[va_idx], move_cls[te_idx]

    # регрессия перемещения
    scaler_y = StandardScaler()
    dxy_tr_s = scaler_y.fit_transform(dxy_tr)
    dxy_va_s = scaler_y.transform(dxy_va)

    reg = MLPRegressor(hidden_layer_sizes=(128, 64),
                       learning_rate_init=0.001, alpha=1e-4,
                       max_iter=200, random_state=RANDOM_STATE,
                       early_stopping=True)
    reg.fit(X_tr, dxy_tr_s)
    pred_dxy_va = scaler_y.inverse_transform(reg.predict(X_va))
    mae_dxy = mean_absolute_error(dxy_va, pred_dxy_va)
    rmse_dxy = np.sqrt(mean_squared_error(dxy_va, pred_dxy_va))
    print(f"Движение: MAE dXY = {mae_dxy:.3f} м, RMSE dXY = {rmse_dxy:.3f} м")

    # классификация "движется / стоит"
    clf = MLPClassifier(hidden_layer_sizes=(128, 64),
                        learning_rate_init=0.001, alpha=1e-4,
                        max_iter=200, random_state=RANDOM_STATE)
    clf.fit(X_tr, cls_tr)
    pred_cls = clf.predict(X_va)
    acc = accuracy_score(cls_va, pred_cls)
    f1 = f1_score(cls_va, pred_cls, average="macro")
    print(f"Движение/покой: accuracy = {acc:.4f}, F1 macro = {f1:.4f}")

    # визуализация: истинные и предсказанные приращения
    plt.figure(figsize=(8, 6))
    plt.scatter(dxy_va[:, 0], dxy_va[:, 1], s=12, alpha=0.5, label="Истинные dX,dY")
    plt.scatter(pred_dxy_va[:, 0], pred_dxy_va[:, 1], s=12, alpha=0.5,
                label="Предсказанные dX,dY")
    plt.xlabel("dLONGITUDE, м")
    plt.ylabel("dLATITUDE, м")
    plt.title("Предсказание вектора перемещения (validation)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "uji_movement_pred.png"), dpi=150)
    plt.close()


# ==================================================================
# main
# ==================================================================
def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("=" * 60)
    print("Загрузка UJIIndoorLoc")
    print("=" * 60)
    df_train, df_val, df_test = load_data()

    print("\nПредобработка...")
    X_tr, X_va, X_te, df_tr_raw, df_va_raw, df_te_raw = preprocess(
        df_train, df_val, df_test
    )
    print("Форма X_train:", X_tr.shape, "X_val:", X_va.shape)

    # цели координат
    y_tr = df_tr_raw[["LONGITUDE", "LATITUDE"]].to_numpy(float)
    y_va = df_va_raw[["LONGITUDE", "LATITUDE"]].to_numpy(float)
    # этаж и здание
    y_floor_tr = df_tr_raw["FLOOR"].to_numpy(int)
    y_floor_va = df_va_raw["FLOOR"].to_numpy(int)
    y_build_tr = df_tr_raw["BUILDINGID"].to_numpy(int)
    y_build_va = df_va_raw["BUILDINGID"].to_numpy(int)

    # --- Базовая регрессия координат ---
    print("\n=== Регрессия координат (MLP) ===")
    coord_res = regress_coords(X_tr, X_va, y_tr, y_va)
    print(f"Train RMSE = {coord_res['rmse_tr']:.2f} м")
    print(f"Val   RMSE = {coord_res['rmse_va']:.2f} м")
    print(f"Val   MAE  = {coord_res['mae_va']:.2f} м")
    print(f"Val   медианная 2D-ошибка = {coord_res['median_err']:.2f} м")
    print(f"Val   90-й перцентиль 2D-ошибки = {coord_res['p90_err']:.2f} м")

    # --- Классификация этажа и здания ---
    print("\n=== Классификация FLOOR ===")
    mlp_floor, floor_pred, acc_tr_f, acc_va_f, f1_f = classify_target(
        X_tr, y_floor_tr, X_va, y_floor_va
    )
    print(f"MLP Floor: train={acc_tr_f:.4f}, val={acc_va_f:.4f}, F1={f1_f:.4f}")
    print(classification_report(y_floor_va, floor_pred, zero_division=0))

    # Perceptron для сравнения
    perc = Perceptron(max_iter=1000, eta0=0.1, random_state=RANDOM_STATE)
    perc.fit(X_tr, y_floor_tr)
    acc_perc = accuracy_score(y_floor_va, perc.predict(X_va))
    print(f"Perceptron Floor val accuracy: {acc_perc:.4f}")

    print("\n=== Классификация BUILDINGID ===")
    mlp_bld, bld_pred, acc_tr_b, acc_va_b, f1_b = classify_target(
        X_tr, y_build_tr, X_va, y_build_va
    )
    print(f"MLP BuildingID: train={acc_tr_b:.4f}, val={acc_va_b:.4f}, F1={f1_b:.4f}")

    # --- Графики по координатам и этажам ---
    plot_results(coord_res, y_va, y_floor_va, floor_pred)

    # --- Эксперименты ---
    experiment_lr(X_tr, y_tr, X_va, y_va, y_floor_tr, y_floor_va)
    experiment_alpha(X_tr, y_tr, X_va, y_va, y_floor_tr, y_floor_va)
    experiment_solver(X_tr, y_floor_tr, X_va, y_floor_va)

    # --- Движение ---
    movement_experiment(df_train)

    print("\nГотово. Графики в папке:", PLOTS_DIR)


if __name__ == "__main__":
    main()