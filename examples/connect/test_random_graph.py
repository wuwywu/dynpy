# encoding: utf-8
"""random_graph 示例：概率版、固定边数版、有向版，看边数与度分布"""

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
# 概率版：候选边 n_node(n_node-1)/2 条，每条以 probability 存在
pre_p, post_p, w_p = dp.random_graph(n_node, probability=0.05, seed=1)
# 固定边数版：直接给边数，内部拒绝采样直到凑够
pre_m, post_m, w_m = dp.random_graph(n_node, n_edges=1000, seed=1)
# 有向版：候选边 n_node(n_node-1) 条，每条只存一次
pre_d, post_d, w_d = dp.connect.directed_random_graph(n_node, probability=0.05, seed=1)

print('概率版  ', dp.connect.summary(pre_p, post_p, n_node))
print('边数版  ', dp.connect.summary(pre_m, post_m, n_node))
print('有向版  ', dp.connect.summary(pre_d, post_d, n_node))
print('边数期望', n_node * (n_node - 1) // 2 * 0.05, n_node * (n_node - 1) * 0.05)

deg_p = np.bincount(pre_p, minlength=n_node)
deg_m = np.bincount(pre_m, minlength=n_node)
deg_d = np.bincount(pre_d, minlength=n_node)
deg_d_in = np.bincount(post_d, minlength=n_node)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
bins = np.arange(0, max(deg_p.max(), deg_m.max(), deg_d.max()) + 2) - 0.5
ax[0].hist(deg_p, bins=bins, alpha=0.6, label='probability=0.05')
ax[0].hist(deg_m, bins=bins, alpha=0.6, label='n_edges=1000')
ax[0].set_xlabel('度')
ax[0].set_ylabel('节点数')
ax[0].set_title('无向随机图的度分布')
ax[0].legend()

ax[1].hist(deg_d, bins=bins, alpha=0.6, label='出度')
ax[1].hist(deg_d_in, bins=bins, alpha=0.6, label='入度')
ax[1].set_xlabel('度')
ax[1].set_ylabel('节点数')
ax[1].set_title('有向随机图的度分布')
ax[1].legend()

plt.tight_layout()
plt.show()
