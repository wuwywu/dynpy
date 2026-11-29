# encoding: utf-8
"""scale_free 示例：度分布呈重尾，看最大度与度分布的双对数斜率"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

n_node = 500
# 初始 5 个点全连接，之后每个新点连 2 条
pre_ids, post_ids, weights = dp.scale_free(n_node, n_init=5, n_add=2, seed=3)
print('边表  ', dp.connect.summary(pre_ids, post_ids, n_node))

deg = np.bincount(pre_ids, minlength=n_node)
print('总边数', pre_ids.size // 2, '最大度', deg.max(), '平均度', round(deg.mean(), 3))
print('前五个度', np.sort(deg)[::-1][:5])

# 度分布的双对数散点，重尾图里应接近一条直线
counts = np.bincount(deg)
kk = np.nonzero(counts)[0]
pp = counts[kk] / n_node

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(deg, bins=np.arange(deg.max() + 2) - 0.5, color='tab:blue')
ax[0].set_xlabel('度')
ax[0].set_ylabel('节点数')
ax[0].set_title('度分布直方图')

ax[1].loglog(kk, pp, 'o', markersize=4, color='tab:red')
ax[1].set_xlabel('度 k')
ax[1].set_ylabel('P(k)')
ax[1].set_title('度分布双对数')
ax[1].grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.show()
