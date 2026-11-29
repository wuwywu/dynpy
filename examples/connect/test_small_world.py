# encoding: utf-8
"""small_world 示例：重连概率从 0 到 1，看聚类系数与平均最短路径的变化"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

n_node = 200
k = 10

probabilities = [0.0, 0.01, 0.05, 0.1, 0.3, 1.0]
cluster, path = [], []
for p in probabilities:
    pre_ids, post_ids, weights = dp.small_world(n_node, k=k, probability=p, seed=2)
    # 边表转 networkx 图，性质直接用 network_properties，不自己算
    G = dp.to_networkx(pre_ids, post_ids, weights, n_node)
    props = dp.network_properties(G)
    cluster.append(props['average_clustering'])
    path.append(props['average_path_length'])
    print('probability=%.2f  边数 %4d  聚类 %.4f  平均路径 %.3f'
          % (p, pre_ids.size // 2, cluster[-1], path[-1]))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].semilogx(np.array(probabilities) + 1e-3, cluster, 'o-')
ax[0].set_xlabel('重连概率')
ax[0].set_ylabel('平均聚类系数')
ax[0].set_title('重连越多，聚类越低')
ax[0].grid(True, alpha=0.3)

ax[1].semilogx(np.array(probabilities) + 1e-3, path, 'o-', color='tab:red')
ax[1].set_xlabel('重连概率')
ax[1].set_ylabel('平均最短路径')
ax[1].set_title('重连越多，路径越短')
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
