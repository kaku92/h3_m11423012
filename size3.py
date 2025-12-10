# -*- coding: utf-8 -*-
"""
Created on Wed Dec  3 10:11:21 2025

@author: Zenbook S16
"""

import pandas as pd
import numpy as np
import time
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import entropy
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
#========== Extra  ==========
from scipy.cluster.hierarchy import linkage, dendrogram


# ========== 讀資料 ==========

df = pd.read_csv("sizes3.csv")
X = df.drop(columns=["class"]).values
y = df["class"].values

# 標準化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ========== Entropy 函式 ==========

def cluster_entropy(true_labels, cluster_labels):
    clusters = np.unique(cluster_labels)
    total = len(true_labels)
    ent_total = 0.0
    
    for c in clusters:
        idx = (cluster_labels == c)
        if idx.sum() == 0:
            continue
        
        subset = true_labels[idx]
        _, counts = np.unique(subset, return_counts=True)
        ent_total += (len(subset) / total) * entropy(counts, base=2)
    
    return ent_total


# ========== Accuracy：用 Hungarian Algorithm 對齊 cluster label 與真實 class ==========

def clustering_accuracy(true_labels, cluster_labels):
    
    cm = confusion_matrix(true_labels, cluster_labels)
    # 我們希望讓整體對角線和最大 => 在 cost 前加負號變成「最大化」
    row_ind, col_ind = linear_sum_assignment(-cm)
    total_correct = cm[row_ind, col_ind].sum()
    return total_correct / len(true_labels)


# ========== K-means (分四群) ==========

start = time.time()
kmeans = KMeans(n_clusters=4,  n_init=10).fit(X_scaled)#random_state=42,
t_km = time.time() - start

labels_km = kmeans.labels_          # 每一筆資料被分到的群（0,1,2,3）
sse_km = kmeans.inertia_            # K-means 內建 SSE

acc_km = clustering_accuracy(y, labels_km)
ent_km = cluster_entropy(y, labels_km)

print("=== K-means (k=4) 結果 ===")
print(f"Time     : {t_km:.6f} 秒")
print(f"SSE      : {sse_km:.4f}")
print(f"Accuracy : {acc_km:.4f}")
print(f"Entropy  : {ent_km:.4f}")


# ========== K-means 分群結果視覺化 (PCA 降維到 2D) + 多次初始化比較 ==========

# 先做 PCA，把標準化後的資料降到 2D
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)

# --- 1. 先畫「這一次」kmeans (n_init=10) 的結果 ---

plt.figure(figsize=(6, 6))

colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

for k in range(4):
    idx = (labels_km == k)
    plt.scatter(
        X_2d[idx, 0],
        X_2d[idx, 1],
        s=30,
        c=colors[k],
        alpha=0.7,
        label=f"Cluster {k+1}"
    )

# 額外在每個點畫上 1/2/3/4 的標記（作業規定標記用 1~4）
for i, c in enumerate(labels_km):
    plt.text(
        X_2d[i, 0],
        X_2d[i, 1],
        str(c + 1),      # 0~3 -> 1~4
        fontsize=6,
        ha='center',
        va='center'
    )

plt.title("K-means Clustering on sizes3 (k=4, n_init=10)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend()
plt.tight_layout()
plt.show()

# --- 2. 額外：K-means 多次隨機初始化結果圖 (n_init=1，比較隨機性) ---

N_RUNS = 4
RANDOM_STATES = [None, None, None, 42]   # 你可以自己改成想看的種子

fig, axes = plt.subplots(1, N_RUNS, figsize=(5 * N_RUNS, 4))

for i, rs in enumerate(RANDOM_STATES):
    start = time.time()
    km_tmp = KMeans(n_clusters=4, n_init=1, random_state=rs).fit(X_scaled)
    labels_tmp = km_tmp.labels_
    sse_tmp = km_tmp.inertia_
    acc_tmp = clustering_accuracy(y, labels_tmp)
    ent_tmp = cluster_entropy(y, labels_tmp)
    t_tmp = time.time() - start

    ax = axes[i]

    # 畫各 cluster 的點
    for k in range(4):
        idx = (labels_tmp == k)
        ax.scatter(
            X_2d[idx, 0],
            X_2d[idx, 1],
            s=20,
            alpha=0.7,
            label=f"Cluster {k+1}"
        )

    # 在每個點上標 1~4（群號）
    for j, c in enumerate(labels_tmp):
        ax.text(
            X_2d[j, 0],
            X_2d[j, 1],
            str(c + 1),
            fontsize=5,
            ha='center',
            va='center'
        )

    rs_str = "None" if rs is None else str(rs)
    ax.set_title(
        f"Run {i+1} (rs={rs_str})\n"
        f"Acc={acc_tmp:.3f}, SSE={sse_tmp:.1f}\nEnt={ent_tmp:.3f}"
    )

    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(True, linestyle='--', alpha=0.4)

# 子圖共享圖例的話可以只留第一個或最後一個
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig("sizes3_kmeans_multi_runs.png", dpi=300, bbox_inches='tight')
plt.show()


# ========== 階層式分群 (AgglomerativeClustering, 4 群) ==========

start = time.time()
hc = AgglomerativeClustering(n_clusters=4, linkage='ward').fit(X_scaled)
t_hc = time.time() - start

labels_hc = hc.labels_    # 取得每筆資料的群編號（0~3）

# ====== 計算 SSE (需自行計算群中心) ======
centers_hc = np.vstack([
    X_scaled[labels_hc == k].mean(axis=0)
    for k in range(4)
])

# SSE 計算
sse_hc = 0.0
for k in range(4):
    idx = (labels_hc == k)
    sse_hc += np.sum((X_scaled[idx] - centers_hc[k])**2)


# ====== Accuracy / Entropy ======
acc_hc = clustering_accuracy(y, labels_hc)
ent_hc = cluster_entropy(y, labels_hc)

print("\n=== Hierarchical Clustering (Ward, 4 clusters) 結果 ===")
print(f"Time     : {t_hc:.6f} 秒")
print(f"SSE      : {sse_hc:.4f}")
print(f"Accuracy : {acc_hc:.4f}")
print(f"Entropy  : {ent_hc:.4f}")


# ========== 階層式分群視覺化 (PCA 2D) ==========

plt.figure(figsize=(6, 6))

colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

for k in range(4):
    idx = (labels_hc == k)
    plt.scatter(
        X_2d[idx, 0],
        X_2d[idx, 1],
        s=30,
        c=colors[k],
        alpha=0.7,
        label=f"Cluster {k+1}"
    )

# 額外標上 1~4 的群號
for i, c in enumerate(labels_hc):
    plt.text(
        X_2d[i, 0],
        X_2d[i, 1],
        str(c + 1),
        fontsize=6,
        ha='center',
        va='center'
    )

plt.title("Hierarchical Clustering (Ward linkage, 4 clusters)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend()
plt.tight_layout()
plt.show()

# ========== DBSCAN：嘗試多組參數，並比較結果 ==========

# 先寫一個 SSE 計算給 DBSCAN 用（略過噪音點 -1）
def dbscan_sse(X, labels):
    unique_labels = [c for c in np.unique(labels) if c != -1]
    if len(unique_labels) == 0:
        return np.nan  # 全部都是 noise 的極端狀況
    sse = 0.0
    for c in unique_labels:
        idx = (labels == c)
        center = X[idx].mean(axis=0)
        sse += np.sum((X[idx] - center) ** 2)
    return sse

# 想測試的 (eps, min_samples) 組合，可以依需要增刪
dbscan_params = [
    (0.30, 5),
    (0.50, 5),
    (0.70, 5),
    (0.50, 10),
]

print("\n=== DBSCAN 結果 ===")

for eps, min_samples in dbscan_params:
    start = time.time()
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X_scaled)
    t_db = time.time() - start

    labels_db = db.labels_

    # 群數與 noise 數量
    n_noise = np.sum(labels_db == -1)
    n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)

    # 如果全部都是 noise，很多指標沒意義，做個保護
    if n_clusters == 0:
        sse_db = np.nan
        acc_db = np.nan
        ent_db = np.nan
    else:
        sse_db  = dbscan_sse(X_scaled, labels_db)
        acc_db  = clustering_accuracy(y, labels_db)
        ent_db  = cluster_entropy(y, labels_db)

    print(f"\n[eps={eps}, min_samples={min_samples}]")
    print(f"Time       : {t_db:.6f} 秒")
    print(f"SSE        : {sse_db:.4f}")
    print(f"Accuracy   : {acc_db:.4f}")
    print(f"Entropy    : {ent_db:.4f}")
    print(f"#clusters  : {n_clusters} (不含 noise)")
    print(f"#noise pts : {n_noise}")

    # ------- 畫圖：用同一個 PCA 2D (X_2d) -------
    plt.figure(figsize=(6, 6))

    # 給 cluster 用的顏色（不含 -1，噪音另外畫）
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red',
              'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray']

    # 先畫各個 cluster（不含 noise）
    for k, c_label in enumerate(sorted(set(labels_db))):
        if c_label == -1:
            continue  # 噪音另外處理
        idx = (labels_db == c_label)
        plt.scatter(
            X_2d[idx, 0],
            X_2d[idx, 1],
            s=30,
            c=colors[k % len(colors)],
            alpha=0.7,
            label=f"Cluster {c_label}"
        )

    # 畫噪音點（label = -1），用黑色「x」表示
    noise_idx = (labels_db == -1)
    if noise_idx.any():
        plt.scatter(
            X_2d[noise_idx, 0],
            X_2d[noise_idx, 1],
            s=30,
            c='k',
            marker='x',
            alpha=0.7,
            label='Noise'
        )

    # 在非 noise 的點上標上群號（+1 讓它從 1 開始）
    for i, lab in enumerate(labels_db):
        if lab == -1:
            continue
        plt.text(
            X_2d[i, 0],
            X_2d[i, 1],
            str(lab + 1),
            fontsize=6,
            ha='center',
            va='center'
        )

    plt.title(f"DBSCAN (eps={eps}, min_samples={min_samples})")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend()
    plt.tight_layout()
    plt.show()

# ========== Hierarchical 四種 linkage 比較表 (single / complete / average / ward) ==========

linkages = ["single", "complete", "average", "ward"]
results_hc = []

for link in linkages:
    start = time.time()
    hc_tmp = AgglomerativeClustering(n_clusters=4, linkage=link).fit(X_scaled)
    t_tmp = time.time() - start

    labels_tmp = hc_tmp.labels_

    # 計算群中心與 SSE
    centers_tmp = np.vstack([
        X_scaled[labels_tmp == k].mean(axis=0)
        for k in range(4)
    ])
    sse_tmp = 0.0
    for k in range(4):
        idx = (labels_tmp == k)
        sse_tmp += np.sum((X_scaled[idx] - centers_tmp[k]) ** 2)

    acc_tmp = clustering_accuracy(y, labels_tmp)
    ent_tmp = cluster_entropy(y, labels_tmp)

    results_hc.append((link, t_tmp, sse_tmp, acc_tmp, ent_tmp))

print("\n=== Hierarchical Clustering 四種 linkage 比較 ===")
print(f"{'Linkage':<10} {'Time(s)':>10} {'SSE':>12} {'Accuracy':>10} {'Entropy':>10}")
for link, t_tmp, sse_tmp, acc_tmp, ent_tmp in results_hc:
    print(f"{link:<10} {t_tmp:10.4f} {sse_tmp:12.4f} {acc_tmp:10.4f} {ent_tmp:10.4f}")


# ========== Hierarchical 抽樣 dendrogram ==========

# 畫出可閱讀的樹狀圖，只抽樣一部分資料
np.random.seed(42)
sample_size = 120  # 抽120 不要太多會看不出來
idx_sample = np.random.choice(X_scaled.shape[0], size=sample_size, replace=False)
X_sample = X_scaled[idx_sample]

# 使用 Ward linkage 做階層式分群
Z = linkage(X_sample, method='ward')

plt.figure(figsize=(10, 4))

# truncate_mode='lastp' 只顯示最後 p 個 cluster，避免線太密
dendrogram(
    Z,
    truncate_mode='lastp',
    p=30,                  # 最後顯示 30 個群，
    show_leaf_counts=True  # 顯示每個群裡的樣本數
)

plt.title(f"Hierarchical Dendrogram (Ward, sample n={sample_size})")
plt.xlabel("Merged clusters")
plt.ylabel("Distance")
plt.tight_layout()
plt.show()

#========== dbcsan多組測試 ==============
# 結論：從32組中有找到一組4群參數，但品質不佳
from sklearn.cluster import DBSCAN
import numpy as np
print("\n=== DBSCAN 參數敏感度分析／密度參數實驗 ===")
for eps in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    for ms in [3, 5, 8, 10]:
        db = DBSCAN(eps=eps, min_samples=ms).fit(X_scaled)
        labels = db.labels_
        n_noise = np.sum(labels == -1)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"eps={eps:.1f}, min_samples={ms} -> clusters={n_clusters}, noise={n_noise}")
        
# ========== DBSCAN：唯一分成 4 群的參數 (eps=0.3, min_samples=10) ==========

best_eps = 0.3
best_min_samples = 10

start = time.time()
db_best = DBSCAN(eps=best_eps, min_samples=best_min_samples).fit(X_scaled)
t_db_best = time.time() - start

labels_best = db_best.labels_

# 計算群數與 noise 數量
n_noise_best = np.sum(labels_best == -1)
unique_labels_best = [c for c in np.unique(labels_best) if c != -1]
n_clusters_best = len(unique_labels_best)

# 指標（略過全 noise 的極端情況）
if n_clusters_best == 0:
    sse_best = np.nan
    acc_best = np.nan
    ent_best = np.nan
else:
    sse_best = dbscan_sse(X_scaled, labels_best)
    acc_best = clustering_accuracy(y, labels_best)
    ent_best = cluster_entropy(y, labels_best)

print("\n=== DBSCAN (eps=0.3, min_samples=10) — 4 群設定結果 ===")
print(f"Time       : {t_db_best:.6f} 秒")
print(f"SSE        : {sse_best:.4f}")
print(f"Accuracy   : {acc_best:.4f}")
print(f"Entropy    : {ent_best:.4f}")
print(f"#clusters  : {n_clusters_best} (不含 noise)")
print(f"#noise pts : {n_noise_best}")

# --------- 視覺化：PCA 2D，一共 4 群 + 噪音 ---------

plt.figure(figsize=(6, 6))

colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red',
          'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray']

# 把真正的 cluster label（例如 0,3,5,7）重新 mapping 成 0,1,2,3
label_to_idx = {lab: i for i, lab in enumerate(sorted(unique_labels_best))}

# 畫每一個 cluster（不含 noise）
for lab in unique_labels_best:
    idx = (labels_best == lab)
    ci = label_to_idx[lab]          # 0~3
    plt.scatter(
        X_2d[idx, 0],
        X_2d[idx, 1],
        s=30,
        c=colors[ci % len(colors)],
        alpha=0.7,
        label=f"Cluster {ci+1}"     # 顯示成 1~4
    )

# 畫 noise（label = -1）
noise_idx = (labels_best == -1)
if noise_idx.any():
    plt.scatter(
        X_2d[noise_idx, 0],
        X_2d[noise_idx, 1],
        s=30,
        c='k',
        marker='x',
        alpha=0.7,
        label='Noise'
    )

# 在非 noise 點上用 1~4 做文字標記
for i, lab in enumerate(labels_best):
    if lab == -1:
        continue
    ci = label_to_idx[lab]
    plt.text(
        X_2d[i, 0],
        X_2d[i, 1],
        str(ci + 1),     # 1~4
        fontsize=6,
        ha='center',
        va='center'
    )

plt.title("DBSCAN on sizes3 (eps=0.3, min_samples=10, 4 clusters)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend()
plt.tight_layout()
plt.show()
    


