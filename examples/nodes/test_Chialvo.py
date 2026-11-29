# encoding: utf-8
"""Chialvo_model 映射示例：3 个节点走 300 步"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

n_node = 3

info = dp.nodes.Chialvo.INFO['Chialvo_model']
y = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()
zero_cpl = tuple(np.zeros(len(info['y0'])))

steps = 300
series = np.zeros((n_node, steps))
t = 0.
for k in range(steps):
    y = dp.algorithms.discrete(dp.Chialvo_model, t, y, 1., zero_cpl)
    series[:, k] = y[:n_node]
    t += 1.

lo = float(series.min())
hi = float(series.max())
spread = float(np.max(np.abs(series[:, -1] - series[0, -1])))
print(f'Chialvo_model: 状态 x 范围 {lo:.3f} 到 {hi:.3f}，末态节点间最大差 {spread:.2e}')

fig, ax = plt.subplots(figsize=(8, 3.5))
for i in range(n_node):
    ax.plot(np.arange(steps), series[i], lw=0.8, marker='.', ms=2, label='节点 %d' % i)
ax.set_xlabel('迭代步数')
ax.set_ylabel('状态 x')
ax.legend(fontsize=8, ncol=n_node)
fig.tight_layout()
plt.show()
