# encoding: utf-8
"""forced_vanderPol_model 节点示例：3 个节点，自有 RK4 定步长"""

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

info = dp.nodes.vanderPol.INFO['forced_vanderPol_model']
y = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()
zero_cpl = tuple(np.zeros(len(info['y0'])))

dt = 0.02
steps = 3000
series = np.zeros((n_node, steps))
t = 0.
for k in range(steps):
    y = dp.RK4(dp.forced_vanderPol_model, t, y, dt, zero_cpl)
    series[:, k] = y[:n_node]
    t += dt
times = np.arange(steps) * dt

lo = float(series.min())
hi = float(series.max())
spread = float(np.max(np.abs(series[:, -1] - series[0, -1])))
print(f'forced_vanderPol_model: 范围 {lo:.3f} 到 {hi:.3f}，末态节点间最大差 {spread:.2e}')

fig, ax = plt.subplots(figsize=(8, 3.5))
for i in range(n_node):
    ax.plot(times, series[i], lw=0.8, label='节点 %d' % i)
ax.set_xlabel('时间 t')
ax.set_ylabel('位移 x')
ax.legend(fontsize=8, ncol=n_node)
fig.tight_layout()
plt.show()
