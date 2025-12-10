import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
# =================================================================
# --- 1. 資料讀取與前處理 ---
# =================================================================
FILE_NAME = 'banana(1).csv'
IMAGE_NAME = 'clustering_comparison.png' # 設定匯出的圖片檔名

try:
    # 讀取 CSV
    df = pd.read_csv(FILE_NAME)
    X_raw = df.iloc[:, :-1].values
    y_true = df.iloc[:, -1].values
    print(f"成功讀取資料: {X_raw.shape}")

except FileNotFoundError:
    print(f"錯誤：找不到檔案 '{FILE_NAME}'。")
    

# 資料標準化
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# =================================================================
# --- 2. 定義評估指標函數 ---
# =================================================================

def calculate_sse(X, labels, centers=None):
    sse = 0
    unique_labels = np.unique(labels)
    unique_labels = [l for l in unique_labels if l != -1]
    for k in unique_labels:
        cluster_points = X[labels == k]
        if centers is not None:
            center = centers[k]
        else:
            center = np.mean(cluster_points, axis=0)
        sse += np.sum((cluster_points - center) ** 2)
    return sse

def calculate_accuracy(true_labels, cluster_labels):

    # 去除 DBSCAN 的 -1 噪音點
    mask = cluster_labels != -1
    if np.sum(mask) == 0:
        return 0.0

    y_t = true_labels[mask]
    y_p = cluster_labels[mask]

    # confusion matrix 的 row 是 true, column 是 predicted
    cm = confusion_matrix(y_t, y_p)

    # 使用匈牙利演算法找最佳 mapping（最大化對角線）
    row_ind, col_ind = linear_sum_assignment(-cm)

    total_correct = cm[row_ind, col_ind].sum()
    return total_correct / len(y_t)

def calculate_entropy(y_true, y_pred):
    total_entropy = 0
    N = len(y_true)
    unique_labels = np.unique(y_pred)
    unique_labels = [l for l in unique_labels if l != -1]
    for k in unique_labels:
        cluster_true_labels = y_true[y_pred == k]
        n_cluster = len(cluster_true_labels)
        counts = np.bincount(pd.factorize(cluster_true_labels)[0])
        probs = counts / n_cluster
        probs = probs[probs > 0]
        e = -np.sum(probs * np.log2(probs))
        total_entropy += (n_cluster / N) * e
    return total_entropy

# =================================================================
# --- 3. 設定模型與執行 ---
# =================================================================

# 參數設定
kmeans_model = KMeans(n_clusters=2, random_state=42, n_init=10)
hierarchical_model = AgglomerativeClustering(n_clusters=2, linkage='single') 
dbscan_model = DBSCAN(eps=0.3, min_samples=5)

models = [
    ("K-means", kmeans_model),
    ("Hierarchical", hierarchical_model),
    ("DBSCAN", dbscan_model)
]

results = []
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, (name, model) in enumerate(models):
 #   print(f"正在執行 {name}...")
    start_time = time.time()
    
    # 訓練
    if name == "K-means":
        model.fit(X)
        labels = model.labels_
        centers = model.cluster_centers_
        params_str = f"n_clusters={model.n_clusters}"
    elif name == "Hierarchical":
        labels = model.fit_predict(X)
        centers = None
        params_str = f"linkage={model.linkage}, n_clusters={model.n_clusters}"
    else: # DBSCAN
        labels = model.fit_predict(X)
        centers = None
        params_str = f"eps={model.eps}, min_samples={model.min_samples}"
        
    elapsed_time = time.time() - start_time
    
    # 計算指標
    sse = calculate_sse(X, labels, centers)
    acc = calculate_accuracy(y_true, labels)
    ent = calculate_entropy(y_true, labels)
    
    # 計算 Clusters 和 Noise
    n_clusters_found = len(set([l for l in labels if l != -1]))
    n_noise = np.sum(labels == -1)
    
    # 儲存數據 (依據新的欄位名稱)
    results.append({
        "Algorithm": name,
        "Parameters": params_str,
        "Time (s)": elapsed_time,
        "SSE": sse,
        "Accuracy": acc,
        "Entropy": ent,
        "#Clusters": n_clusters_found,
        "#Noise": n_noise
    })
    
    # 繪圖
    ax = axes[i]
    markers = {0: 'o', 1: '+', -1: 'x'}
    colors = {0: 'red', 1: 'blue', -1: 'gray'}
    unique_lbls = np.unique(labels)
    
    for lbl in unique_lbls:
        subset = X[labels == lbl]
        key = lbl % 2 if lbl != -1 else -1
        m = markers.get(key, '.')
        c = colors.get(key, 'k')
        label_name = f"Group {lbl}" if lbl != -1 else "Noise"
        
        ax.scatter(subset[:, 0], subset[:, 1], marker=m, c=c, label=label_name, s=40, alpha=0.6)
    
    ax.set_title(f"{name}\nAcc: {acc:.2f}")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()

# =================================================================
# --- 4. 匯出圖片 ---
# =================================================================

print(f"\n正在儲存圖片至 {IMAGE_NAME} ...")
plt.savefig(IMAGE_NAME, dpi=300, bbox_inches='tight')
print("圖片儲存完成！")

plt.show()
# =================================================================
# --- Hierarchical Clustering 四種 linkage 比較 ---
# =================================================================

# 使用 Agglomerative Clustering 的所有主要 linkage 類型
linkage_types = ['single', 'complete', 'average', 'ward']
hierarchical_linkage_results = []
n_clusters_h = 2 # 確保使用 k=2 進行比較

for linkage_type in linkage_types:
#    print(f"正在執行 Hierarchical (Linkage: {linkage_type})...")
    
    start_time = time.time()
    
    # 建立模型
    hierarchical_link = AgglomerativeClustering(n_clusters=n_clusters_h, linkage=linkage_type)
    labels = hierarchical_link.fit_predict(X)
    
    elapsed_time = time.time() - start_time
    
    # 計算指標
    sse = calculate_sse(X, labels) # Hierarchical 無 centers 參數
    acc = calculate_accuracy(y_true, labels)
    ent = calculate_entropy(y_true, labels)
    
    # 儲存結果
    hierarchical_linkage_results.append({
        'Linkage': linkage_type,
        'Time (s)': elapsed_time, 
        'SSE': sse, 
        'Accuracy': acc, 
        'Entropy': ent, 
    })

# 輸出 Linkage 比較表格
linkage_df = pd.DataFrame(hierarchical_linkage_results)

print("\n=== Hierarchical Clustering Linkage 比較結果 ===")
# 指定欄位順序並格式化顯示
print(linkage_df.to_string(index=False, formatters={
    'Time (s)': '{:,.4f}'.format,
    'SSE': '{:,.4f}'.format,
    'Accuracy': '{:,.4f}'.format,
    'Entropy': '{:,.4f}'.format
}))

# 匯出 CSV 
linkage_df.to_csv("hierarchical_linkage_results.csv", index=False, encoding='utf-8-sig', float_format='%.4f')
print("\nLinkage 比較表格已匯出至 hierarchical_linkage_results.csv")

# =================================================================
# --- 額外區塊：繪製 Hierarchical Clustering 的階層圖 (Dendrogram) ---
# --- 需求：single linkage，抽樣 n=120，p=30 只顯示後段較重要的合併結果 ---
# =================================================================
import scipy.cluster.hierarchy as sch

print("\n=== 繪製 Hierarchical dendrogram (Single Linkage, sample n=120, lastp=30) ===")

# --- 1. 設定中文字體 (解決中文顯示亂碼問題) ---
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

linkage_type_dendrogram = 'single'
N_FULL = X.shape[0]
N_SAMPLE = 120

# --- 2. 數據抽樣 ---
if N_FULL > N_SAMPLE:
    # 為了結果可重現，先固定隨機種子
    np.random.seed(42)
    # 隨機選擇 N_SAMPLE 個不重複的索引
    sample_indices = np.random.choice(N_FULL, N_SAMPLE, replace=False)
    X_sample_data = X[sample_indices, :]
    N_used = N_SAMPLE
    print(f"數據已抽樣為 N={N_SAMPLE} 筆。")
else:
    X_sample_data = X
    N_used = N_FULL
    print(f"數據筆數不足 120 筆，使用全部 N={N_used} 筆數據。")

# --- 3. 計算連結矩陣 (使用抽樣數據) ---
Z = sch.linkage(X_sample_data, method=linkage_type_dendrogram)

# --- 4. 繪製階層圖：只顯示最後 30 個合併結果 (後段較重要) ---
plt.figure(figsize=(15, 6))

sch.dendrogram(
    Z,
    truncate_mode='lastp',  # 只顯示最後 p 個合併
    p=30,                   # 顯示最後 30 個 cluster
    show_leaf_counts=True   # 標出每個葉子（cluster）底下有幾個樣本
)

plt.title(
    f'Hierarchical dendrogram (Linkage: {linkage_type_dendrogram}, '
    f'Sample n={N_used}, lastp=30)',
    fontsize=16
)
plt.xlabel('Merged Clusters')
plt.ylabel('Distance')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 儲存圖片
dendrogram_image_name = f'dendrogram_{linkage_type_dendrogram}_n{N_used}_lastp30.png'
plt.savefig(dendrogram_image_name, dpi=300, bbox_inches='tight')
print(f"階層圖已儲存至 {dendrogram_image_name}！")
plt.show()

# =================================================================
# --- K-means 重複執行設定 + 圖視化 ---
# =================================================================

K_CLUSTERS = 2 
N_RUNS = 4 
kmeans_runs_results_detailed = []

# 設置每次執行的隨機種子列表
# None 代表隨機初始化；42 代表固定初始化
RANDOM_STATES = [None, None, None, 42] 

# 額外存起來給後面畫圖用（不要放進 DataFrame）
kmeans_runs_for_plot = []

for run_i, rs in enumerate(RANDOM_STATES):
    seed_display = 'None (隨機)' if rs is None else str(rs)
    
    start_time = time.time()
    
    # 關鍵設定：n_init=1 確保只運行一次初始化，暴露隨機性
    kmeans = KMeans(n_clusters=K_CLUSTERS, n_init=1, random_state=rs)
    
    # 訓練模型
    kmeans.fit(X)  # 使用標準化數據 X
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_
    
    elapsed_time = time.time() - start_time
    
    # 計算指標
    sse = calculate_sse(X, labels, centers)
    acc = calculate_accuracy(y_true, labels) 
    ent = calculate_entropy(y_true, labels)
    
    # 儲存結果（給表格用）
    kmeans_runs_results_detailed.append({
        "Run": f"第 {run_i + 1} 次",
        "Random State": rs,
        "Time (s)": elapsed_time,
        "SSE": sse,
        "Accuracy": acc,
        "Entropy": ent
    })
    
    # 儲存結果（給畫圖用）
    kmeans_runs_for_plot.append({
        "run_idx": run_i + 1,
        "random_state": rs,
        "labels": labels,
        "centers": centers,
        "sse": sse,
        "acc": acc,
        "ent": ent
    })

# --- 輸出結果表格 ---
runs_df_detailed = pd.DataFrame(kmeans_runs_results_detailed)

# 調整 'Random State' 欄位的顯示
runs_df_detailed['Random State'] = runs_df_detailed['Random State'].apply(
    lambda x: 'None' if x is None else str(x)
)

print("\n===  K-means 單次初始化執行結果比較 (n_init=1) ===")
# 格式化顯示
print(runs_df_detailed.to_string(index=False, formatters={
    'Time (s)': '{:,.6f}'.format,
    'SSE': '{:,.4f}'.format,
    'Accuracy': '{:,.4f}'.format,
    'Entropy': '{:,.4f}'.format
}))

# --- 視覺化每一次 K-means 的分群結果 ---
# 這裡畫出 N_RUNS 張子圖，看不同 random_state 切出來的結果

fig, axes = plt.subplots(1, N_RUNS, figsize=(5 * N_RUNS, 4))

if N_RUNS == 1:
    axes = [axes]  # 保證可以用迴圈

for ax, run_info in zip(axes, kmeans_runs_for_plot):
    labels = run_info["labels"]
    centers = run_info["centers"]
    acc = run_info["acc"]
    sse = run_info["sse"]
    ent = run_info["ent"]
    rs = run_info["random_state"]
    run_idx = run_info["run_idx"]
    
    unique_lbls = np.unique(labels)
    
    # 用 cluster label 當顏色，直接丟給 matplotlib 讓它自動配色
    for lbl in unique_lbls:
        subset = X[labels == lbl]
        ax.scatter(subset[:, 0], subset[:, 1],
                   s=15, alpha=0.6, label=f"Cluster {lbl}")
    
    # 標出群中心
    ax.scatter(centers[:, 0], centers[:, 1],
               marker='x', s=80, linewidths=2, label='Centers')
    
    rs_str = 'None' if rs is None else str(rs)
    ax.set_title(
        f"Run {run_idx} (rs={rs_str})\n"
        f"Acc={acc:.3f}, SSE={sse:.1f}, Ent={ent:.3f}"
    )
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("banana_kmeans_runs_visualization.png", dpi=300, bbox_inches='tight')
print("\nK-means 多次執行的視覺化圖已儲存至 kmeans_runs_visualization.png")
plt.show()


# =================================================================
# --- 5. 輸出表格 (依照指定順序) ---
# =================================================================

results_df = pd.DataFrame(results)

# 指定欄位順序
cols = ["Algorithm", "Parameters", "Time (s)", "SSE", "Accuracy", "Entropy", "#Clusters", "#Noise"]
results_df = results_df[cols]

print("\n=== 分群演算法詳細比較結果 ===")
# 格式化顯示
print(results_df.to_string(formatters={
    'Time (s)': '{:,.4f}'.format,
    'SSE': '{:,.4f}'.format,
    'Accuracy': '{:,.4f}'.format,
    'Entropy': '{:,.4f}'.format
}))

# =================================================================
# --- 額外：DBSCAN 多參數組合實驗 (eps × min_samples) ---
# =================================================================

# 想測試的 eps、min_samples 組合（你可以自己改喜歡的範圍）
eps_list = [0.1, 0.2, 0.3, 0.4, 0.5]
min_samples_list = [3, 5, 10]

dbscan_param_results = []

print("\n=== DBSCAN 多參數組合實驗結果 ===")

for eps in eps_list:
    for ms in min_samples_list:
        # 建立 DBSCAN 模型
        model = DBSCAN(eps=eps, min_samples=ms)

        start_time = time.time()
        labels = model.fit_predict(X)   # X 是你前面標準化後的資料
        elapsed_time = time.time() - start_time

        # 計算指標（沿用你前面定義好的函數）
        sse = calculate_sse(X, labels)
        acc = calculate_accuracy(y_true, labels)
        ent = calculate_entropy(y_true, labels)

        n_clusters_found = len(set([l for l in labels if l != -1]))
        n_noise = np.sum(labels == -1)

        dbscan_param_results.append({
            "eps": eps,
            "min_samples": ms,
            "Time (s)": elapsed_time,
            "SSE": sse,
            "Accuracy": acc,
            "Entropy": ent,
            "#Clusters": n_clusters_found,
            "#Noise": n_noise
        })

# 轉成 DataFrame
dbscan_df = pd.DataFrame(dbscan_param_results)

# 你可以選擇排序，例如依 Accuracy 由大到小、Entropy 由小到大
dbscan_df = dbscan_df.sort_values(
    by=["Accuracy", "Entropy"],
    ascending=[False, True]
).reset_index(drop=True)

# 螢幕輸出（格式化）
print(dbscan_df.to_string(index=False, formatters={
    'Time (s)': '{:,.4f}'.format,
    'SSE': '{:,.4f}'.format,
    'Accuracy': '{:,.4f}'.format,
    'Entropy': '{:,.4f}'.format
}))

# 輸出成 CSV 檔
dbscan_df.to_csv("dbscan_param_search_results.csv",
                 index=False,
                 encoding='utf-8-sig',
                 float_format='%.4f')
print("\nDBSCAN 參數搜尋結果已匯出至 dbscan_param_search_results.csv")


# 匯出 CSV
results_df.to_csv("clustering_results.csv", index=False, encoding='utf-8-sig', float_format='%.4f')
print("\n表格已匯出至 clustering_results.csv")