# encoding: utf-8
"""Huber_Braun_model 节点示例：3 个节点，自有 RK4 定步长"""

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

info = dp.nodes.Huber_Braun.INFO['Huber_Braun_model']
# 状态按变量分段排列，先 n_node 个节点的第一个变量，再依次往后，用外积铺初值
y = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()
zero_cpl = tuple(np.zeros(len(info['y0'])))

# 自有 RK4 定步长，模型参数全部走签名默认值，只给零耦合电流
dt = 0.01
steps = 5000
series = np.zeros((n_node, steps))
t = 0.
for k in range(steps):
    y = dp.RK4(dp.Huber_Braun_model, t, y, dt, zero_cpl)
    series[:, k] = y[:n_node]
    t += dt
times = np.arange(steps) * dt

lo = float(series.min())
hi = float(series.max())
spread = float(np.max(np.abs(series[:, -1] - series[0, -1])))
print(f'Huber_Braun_model: 范围 {lo:.3f} 到 {hi:.3f}，末态节点间最大差 {spread:.2e}')

fig, ax = plt.subplots(figsize=(8, 3.5))
for i in range(n_node):
    ax.plot(times, series[i], lw=0.8, label='节点 %d' % i)
ax.set_xlabel('时间 t')
ax.set_ylabel('膜电位 V')
ax.legend(fontsize=8, ncol=n_node)
fig.tight_layout()
plt.show()
