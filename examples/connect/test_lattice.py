# encoding: utf-8
"""lattice 示例：环、二维网格、二分随机连接"""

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
print('无向环 k=4      ', dp.connect.summary(*dp.ring_lattice(n_node, 4)[:2], n_node))
print('有向环 k=3      ', dp.connect.summary(*dp.connect.directed_ring_lattice(n_node, 3)[:2], n_node))
print('二分随机        ', dp.connect.summary(*dp.binary_random(20, 40, probability=0.1, seed=4)[:2], 40))

# 二维网格四种口径，节点按行优先编号 idx = i * n_y + j
for name, kw in [('4 邻接 无流', dict(periodic=False, diagonal=False)),
                 ('4 邻接 周期', dict(periodic=True, diagonal=False)),
                 ('8 邻接 无流', dict(periodic=False, diagonal=True)),
                 ('8 邻接 周期', dict(periodic=True, diagonal=True))]:
    pre_ids, post_ids, weights = dp.grid_2d(6, 8, **kw)
    print('%-14s' % name, dp.connect.summary(pre_ids, post_ids, 48))

# 把 8 邻接的无流网格画出来，边上标节点编号和行列关系
n_x, n_y = 4, 5
pre_ids, post_ids, weights = dp.grid_2d(n_x, n_y, periodic=False, diagonal=True)
A = dp.to_dense(pre_ids, post_ids, weights, n_x * n_y)

fig, ax = plt.subplots(figsize=(6, 7))
for i in range(n_x):
    for j in range(n_y):
        ax.plot(j, -i, 'o', color='tab:blue', markersize=12)
        ax.text(j, -i, str(i * n_y + j), ha='center', va='center',
                color='white', fontsize=8)
for a, b in zip(pre_ids, post_ids):
    ia, ja = divmod(int(a), n_y)
    ib, jb = divmod(int(b), n_y)
    ax.plot([ja, jb], [-ia, -ib], color='tab:gray', lw=0.8, alpha=0.7)

ax.set_title('8 邻接无流网格，节点编号 idx = i * n_y + j')
ax.set_xlabel('列 j')
ax.set_ylabel('行 i')
ax.set_xticks(range(n_y))
ax.set_yticks([-i for i in range(n_x)])
ax.set_yticklabels(range(n_x))
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.show()
