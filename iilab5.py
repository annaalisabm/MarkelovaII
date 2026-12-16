import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score)

# ------------------------------------------------------------
DATA_PATH = r"C:\Users\Alisa\PycharmProjects\pythonProject3\aaai2014.csv\[UCI] AAAI-14 Accepted Papers - Papers.csv"
PLOTS_DIR = "plots"
RANDOM_STATE = 42


# ============================================================
# 1. Загрузка данных
# ============================================================
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse

DATA_PATH = r"C:\Users\Alisa\PycharmProjects\pythonProject3\aaai2014.csv\[UCI] AAAI-14 Accepted Papers - Papers.csv"


def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл {path} не найден.")

    df = pd.read_csv(path)
    print("Исходная форма:", df.shape)
    print("Колонки:", list(df.columns))

    # --- 1. Текстовые признаки через TF-IDF ---
    # объединяем значимые текстовые поля (если есть)
    text_cols = [c for c in ("title", "keywords", "topics", "abstract")
                 if c in df.columns]
    text = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)

    tfidf = TfidfVectorizer(max_features=300, stop_words="english",
                            ngram_range=(1, 2))
    X_text = tfidf.fit_transform(text)

    # --- 2. Числовые признаки, вычисляемые из текста ---
    extra = pd.DataFrame(index=df.index)
    if "title" in df.columns:
        extra["title_len"] = df["title"].fillna("").astype(str).str.len()
        extra["title_words"] = df["title"].fillna("").astype(str).str.split().str.len()
    if "abstract" in df.columns:
        extra["abs_len"] = df["abstract"].fillna("").astype(str).str.len()
        extra["abs_words"] = df["abstract"].fillna("").astype(str).str.split().str.len()
    if "authors" in df.columns:
        extra["n_authors"] = df["authors"].fillna("").astype(str).str.count(",") + 1
    if "keywords" in df.columns:
        extra["n_keywords"] = df["keywords"].fillna("").astype(str).apply(
            lambda s: len([x for x in re.split(r"[;,]", s) if x.strip()])
        )
    if "topics" in df.columns:
        extra["n_topics"] = df["topics"].fillna("").astype(str).apply(
            lambda s: len([x for x in re.split(r"[;,]", s) if x.strip()])
        )
    if extra.shape[1] == 0:
        extra["len_all"] = text.str.len()

    # --- 3. Стандартизуем числовые доп. признаки ---
    from sklearn.preprocessing import StandardScaler
    X_num = StandardScaler().fit_transform(extra.to_numpy(dtype=float))

    # --- 4. Объединяем TF-IDF и числовые ---
    X = sparse.hstack([X_text, sparse.csr_matrix(X_num)]).toarray()
    print(f"Признаков после построения: {X.shape[1]}, объектов: {X.shape[0]}")

    return X, df

# ============================================================
# 2. Масштабирование
# ============================================================
def scale_features(X):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return Xs


# ============================================================
# 3. Метрики
# ============================================================
def cluster_metrics(X, labels):
    """Возвращает dict метрик; для 1 кластера/шума возвращает None."""
    labels = np.asarray(labels)
    unique = set(labels)
    # убираем шум (-1) для подсчёта
    mask = labels != -1
    if mask.sum() < 2:
        return {"silhouette": None, "calinski": None, "davies": None,
                "n_clusters": len(unique - {-1}), "n_noise": int((labels == -1).sum())}
    n_clusters = len(set(labels[mask]))
    if n_clusters < 2:
        return {"silhouette": None, "calinski": None, "davies": None,
                "n_clusters": n_clusters, "n_noise": int((labels == -1).sum())}

    return {
        "silhouette": float(silhouette_score(X[mask], labels[mask])),
        "calinski": float(calinski_harabasz_score(X[mask], labels[mask])),
        "davies": float(davies_bouldin_score(X[mask], labels[mask])),
        "n_clusters": n_clusters,
        "n_noise": int((labels == -1).sum()),
    }


# ============================================================
# 4. KMeans: подбор k (elbow + silhouette)
# ============================================================
def kmeans_experiment(X, k_min=2, k_max=10):
    ks = list(range(k_min, k_max + 1))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        inertia.append(km.inertia_)
        m = cluster_metrics(X, labels)
        sil.append(m["silhouette"] if m["silhouette"] is not None else np.nan)
        print(f"KMeans k={k}: inertia={km.inertia_:.2f}, "
              f"silhouette={sil[-1]:.4f}")

    # График elbow + silhouette
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(ks, inertia, "o-", color="tab:blue", label="Inertia (elbow)")
    ax1.set_xlabel("k (число кластеров)")
    ax1.set_ylabel("Inertia", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(ks, sil, "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    plt.title("KMeans: elbow и silhouette от k")
    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "kmeans_elbow_silhouette.png"), dpi=120)
    plt.close()

    best_k = ks[int(np.nanargmax(sil))]
    print(f"KMeans: лучший k по silhouette = {best_k}")
    return best_k, ks, inertia, sil


# ============================================================
# 5. DBSCAN: подбор eps/min_samples
# ============================================================
def dbscan_experiment(X, min_samples_list=(3, 5, 10), eps_list=None):
    if eps_list is None:
        # оцениваем диапазон eps по k-distance
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=5).fit(X)
        dist, _ = nn.kneighbors(X)
        kdist = np.sort(dist[:, -1])
        eps_lo = np.percentile(kdist, 5)
        eps_hi = np.percentile(kdist, 95)
        eps_list = np.linspace(eps_lo, eps_hi, 12)

    best = {"silhouette": -1, "eps": None, "min_samples": None,
            "labels": None, "metrics": None}
    rows = []
    for ms in min_samples_list:
        for eps in eps_list:
            db = DBSCAN(eps=float(eps), min_samples=ms)
            labels = db.fit_predict(X)
            m = cluster_metrics(X, labels)
            rows.append((ms, eps, m))
            print(f"DBSCAN eps={eps:.3f}, min_samples={ms}: "
                  f"clusters={m['n_clusters']}, noise={m['n_noise']}, "
                  f"silhouette={m['silhouette']}")
            if m["silhouette"] is not None and m["silhouette"] > best["silhouette"]:
                best.update({"silhouette": m["silhouette"], "eps": eps,
                             "min_samples": ms, "labels": labels, "metrics": m})

    print(f"DBSCAN: лучший eps={best['eps']}, min_samples={best['min_samples']}, "
          f"silhouette={best['silhouette']:.4f}")
    return best, rows


# ============================================================
# 6. AgglomerativeClustering: подбор k
# ============================================================
def agglomerative_experiment(X, k_min=2, k_max=10):
    ks = list(range(k_min, k_max + 1))
    sil = []
    for k in ks:
        ac = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = ac.fit_predict(X)
        m = cluster_metrics(X, labels)
        sil.append(m["silhouette"])
        print(f"Agglomerative k={k}: silhouette={sil[-1]:.4f}")
    best_k = ks[int(np.nanargmax(sil))]
    print(f"Agglomerative: лучший k = {best_k}")
    return best_k, ks, sil


# ============================================================
# 7. GaussianMixture: подбор k
# ============================================================
def gmm_experiment(X, k_min=2, k_max=10):
    ks = list(range(k_min, k_max + 1))
    sil, bic = [], []
    for k in ks:
        gmm = GaussianMixture(n_components=k, covariance_type="full",
                              random_state=RANDOM_STATE)
        labels = gmm.fit_predict(X)
        m = cluster_metrics(X, labels)
        sil.append(m["silhouette"])
        bic.append(gmm.bic(X))
        print(f"GMM k={k}: silhouette={sil[-1]:.4f}, BIC={bic[-1]:.2f}")
    best_k = ks[int(np.nanargmax(sil))]
    print(f"GMM: лучший k = {best_k} (по silhouette)")
    return best_k, ks, sil, bic


# ============================================================
# 8. Визуализация (PCA 2D) для итоговых моделей
# ============================================================
def plot_clusters(X, labels, title, filename):
    if X.shape[1] > 2:
        X2 = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    else:
        X2 = X
    plt.figure(figsize=(8, 6))
    plt.scatter(X2[:, 0], X2[:, 1], c=labels, cmap="tab10", s=12, alpha=0.7)
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(label="cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=120)
    plt.close()


# ============================================================
# main
# ============================================================
def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("Загрузка данных...")
    X, df = load_data()

    print("\nМасштабирование признаков (StandardScaler)...")
    Xs = scale_features(X)
    print(f"Форма X после масштабирования: {Xs.shape}")

    results = {}

    # --- KMeans ---
    print("\n=== KMeans: подбор k ===")
    best_k_km, ks_km, inertia, sil_km = kmeans_experiment(Xs)
    km = KMeans(n_clusters=best_k_km, n_init=10, random_state=RANDOM_STATE)
    labels_km = km.fit_predict(Xs)
    results["KMeans"] = cluster_metrics(Xs, labels_km)
    print("KMeans лучшие метрики:", results["KMeans"])
    plot_clusters(Xs, labels_km, f"KMeans (k={best_k_km})",
                  "clusters_kmeans.png")

    # --- DBSCAN ---
    print("\n=== DBSCAN: подбор eps/min_samples ===")
    best_db, _ = dbscan_experiment(Xs)
    results["DBSCAN"] = best_db["metrics"]
    print("DBSCAN лучшие метрики:", results["DBSCAN"])
    plot_clusters(Xs, best_db["labels"],
                  f"DBSCAN (eps={best_db['eps']:.3f}, min_samples={best_db['min_samples']})",
                  "clusters_dbscan.png")

    # --- Agglomerative ---
    print("\n=== Agglomerative: подбор k ===")
    best_k_ag, ks_ag, sil_ag = agglomerative_experiment(Xs)
    ag = AgglomerativeClustering(n_clusters=best_k_ag, linkage="ward")
    labels_ag = ag.fit_predict(Xs)
    results["Agglomerative"] = cluster_metrics(Xs, labels_ag)
    print("Agglomerative лучшие метрики:", results["Agglomerative"])
    plot_clusters(Xs, labels_ag, f"Agglomerative (k={best_k_ag})",
                  "clusters_agglomerative.png")

    # --- GaussianMixture ---
    print("\n=== GaussianMixture: подбор k ===")
    best_k_gmm, ks_gmm, sil_gmm, bic_gmm = gmm_experiment(Xs)
    gmm = GaussianMixture(n_components=best_k_gmm, covariance_type="full",
                          random_state=RANDOM_STATE)
    labels_gmm = gmm.fit_predict(Xs)
    results["GaussianMixture"] = cluster_metrics(Xs, labels_gmm)
    print("GMM лучшие метрики:", results["GaussianMixture"])
    plot_clusters(Xs, labels_gmm, f"GaussianMixture (k={best_k_gmm})",
                  "clusters_gmm.png")

    # --- Сводная таблица сравнения ---
    print("\n" + "=" * 80)
    print("СВОДНОЕ СРАВНЕНИЕ АЛГОРИТМОВ")
    print("=" * 80)
    print(f"{'Алгоритм':<18} | {'clusters':>8} | {'noise':>6} | "
          f"{'silhouette':>11} | {'calinski':>10} | {'davies':>8}")
    print("-" * 80)
    for name, m in results.items():
        print(f"{name:<18} | {m['n_clusters']:>8} | {m['n_noise']:>6} | "
              f"{m['silhouette']:>11.4f} | {m['calinski']:>10.1f} | "
              f"{m['davies']:>8.4f}")

    # График сравнения по silhouette
    names = list(results.keys())
    sil_vals = [results[n]["silhouette"] if results[n]["silhouette"] is not None
                else 0 for n in names]
    plt.figure(figsize=(8, 5))
    plt.bar(names, sil_vals, color="tab:blue")
    plt.ylabel("Silhouette")
    plt.title("Сравнение алгоритмов по Silhouette")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "algorithms_silhouette.png"), dpi=120)
    plt.close()

    best_algo = max(results, key=lambda n: results[n]["silhouette"]
                    if results[n]["silhouette"] is not None else -1)
    print(f"\nЛучший алгоритм по silhouette: {best_algo}")
    print(f"\nГрафики сохранены в '{PLOTS_DIR}/'")


if __name__ == "__main__":
    main()