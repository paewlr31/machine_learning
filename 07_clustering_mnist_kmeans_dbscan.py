# %%
import numpy as np
import pickle
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from sklearn.datasets import fetch_openml
import numpy as np
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
mnist.target = mnist.target.astype(np.uint8)
X = mnist["data"]
y = mnist["target"]

# %%
cluster_range = range(8, 13)
silhouette_scores = []

for k in cluster_range:

    best_model = KMeans(n_clusters=k, n_init=10)
    best_model.fit(X)
    labels = best_model.labels_
    score = silhouette_score(X, labels)
    silhouette_scores.append(score)
    print(f"klastry: {k}, silhouette score: {score:.4f}")

with open('kmeans_sil.pkl', 'wb') as f:
    pickle.dump(silhouette_scores, f)

# %%
najlepszy_k = np.argmax(silhouette_scores) + 8
print(najlepszy_k)
# najlepszy wynik to 8 wiec profesor nie ma racji


# %%
from sklearn.metrics import confusion_matrix

best_model = KMeans(n_clusters=10, n_init=10)
best_model.fit(X)
labels = best_model.labels_

conf_mat = confusion_matrix(y, labels)

row_argmax = [np.argmax(row) for row in conf_mat]

unique_sorted = sorted(set(row_argmax))

with open('kmeans_argmax.pkl', 'wb') as f:
    pickle.dump(unique_sorted, f)

print(conf_mat)
print(unique_sorted)


# %%
distances = []

for i in range(300):
    x1 = X[i]
    for j in range(len(X)):
        if i == j:
            continue
        x2 = X[j]
        dist = np.linalg.norm(x1 - x2)
        if dist > 0:
            distances.append(dist)

distances = sorted(distances)
top_10_smallest = distances[:10]

with open("dist.pkl", "wb") as f:
    pickle.dump(top_10_smallest, f)

print(top_10_smallest)

# %%
from sklearn.cluster import DBSCAN

s = np.mean(top_10_smallest[:3])

eps_list = np.arange(s, s + 0.10 * s + 0.001, 0.04 * s)

num_labels_list = []

for eps in eps_list:
    db = DBSCAN(eps=eps, min_samples=5)
    labels = db.fit_predict(X)
    num_labels = len(set(labels))
    num_labels_list.append(num_labels)

with open("dbscan_len.pkl", "wb") as f:
    pickle.dump(num_labels_list, f)

print(eps_list)
print(num_labels_list)


