# encoding: utf-8
"""Iz 节点示例：RK4 步进，每步调用 spikes_eval_Iz 复位"""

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

info = dp.nodes.Iz.INFO['Iz_model']

y = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()
flag = np.zeros(n_node)
times = np.zeros(n_node)
dt = 0.1
steps = 600
series = np.zeros((n_node, steps))
fires = 0
t = 0.
for k in range(steps):
    y = dp.algorithms.RK4(dp.nodes.Iz_model, t, y, dt, (0., 0.))
    dp.nodes.spikes_eval_Iz(t, y, flag, times)
    fires += int(flag.sum())
    series[:, k] = y[:n_node]
    t += dt

lo = float(series.min())
hi = float(series.max())
spread = float(np.max(np.abs(series[:, -1] - series[0, -1])))
print(f'Iz_model: 膜电位 V 范围 {lo:.3f} 到 {hi:.3f}，累计放电 {fires} 次，末态节点间最大差 {spread:.2e}')

fig, ax = plt.subplots(figsize=(8, 3.5))
for i in range(n_node):
    ax.plot(np.arange(steps) * dt, series[i], lw=0.8, label='节点 %d' % i)
ax.set_xlabel('时间 t')
ax.set_ylabel('膜电位 V')
ax.legend(fontsize=8, ncol=n_node)
fig.tight_layout()
plt.show()
