# encoding: utf-8
"""rewire 示例：重连比例对边数、对称性和度分布的影响"""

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
pre_ids0, post_ids0, weights0 = dp.small_world(n_node, k=6, probability=0.1, seed=2)
print('起始  ', dp.connect.summary(pre_ids0, post_ids0, n_node))
deg0 = np.bincount(pre_ids0, minlength=n_node)

etas = [0.0, 0.1, 0.3, 0.6, 1.0]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
bins = np.arange(0, 40) - 0.5

for eta in etas:
    # 传三元组走稀疏路径，输出仍是边表
    pre_ids, post_ids, weights = dp.rewire(pre_ids0, post_ids0, weights0, n_node, eta, 7)
    s = dp.connect.summary(pre_ids, post_ids, n_node)
    print('eta=%.1f' % eta, s)
    ax[0].hist(np.bincount(pre_ids, minlength=n_node), bins=bins, alpha=0.35,
               label='eta=%.1f' % eta)
ax[0].set_xlabel('度')
ax[0].set_ylabel('节点数')
ax[0].set_title('重连比例对度分布的影响')
ax[0].legend()

# 用 dense=True 直接拿矩阵，也可以再转回边表
for eta in etas:
    B = dp.rewire(pre_ids0, post_ids0, weights0, n_node, eta, 7, dense=True)
    ax[1].plot([eta], [B.sum()], 'o', color='tab:red')
ax[1].set_xlabel('重连比例')
ax[1].set_ylabel('矩阵元素和')
ax[1].set_title('边数守恒')
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
