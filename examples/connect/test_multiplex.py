# encoding: utf-8
"""multiplex 示例：同一组节点叠多层，只演示建立，稀疏四数组和三维张量两种口径。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

n_node = 30
n_layer = 3

# 各层用不同的连接概率，概率数组长度等于层数
# 稀疏口径：四数组，layer 是层编号，其余和普通边表一致
layer, pre_ids, post_ids, weights = dp.multiplex_network(
    n_node, n_layer, probability=np.array([0.08, 0.15, 0.25]), seed=3)
print('多层边表', layer.size, '行，各层边数',
      [int((layer == l).sum()) for l in range(n_layer)])

# dense=True 给三维张量，每层一个邻接矩阵
tensor = dp.multiplex_network(
    n_node, n_layer, probability=np.array([0.08, 0.15, 0.25]),
    seed=3, dense=True)
print('三维张量', tensor.shape)

# 有向口径，每条边只存一次
d_layer, d_pre_ids, d_post_ids, d_weights = dp.multiplex_network(
    n_node, n_layer, probability=0.12, seed=3, directed=True)
print('有向多层', d_layer.size, '行')

# 每层一个邻接矩阵，直接取张量的第 l 层
fig, ax = plt.subplots(1, n_layer, figsize=(13, 4.2))
for l in range(n_layer):
    ax[l].imshow(tensor[l], cmap='Blues', interpolation='nearest')
    ax[l].set_title('第 %d 层邻接' % l)
    ax[l].set_xlabel('节点')
    ax[l].set_ylabel('节点')

plt.tight_layout()
plt.show()
