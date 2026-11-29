# encoding: utf-8
"""ZBKE_model 节点示例：3 个节点，强刚性模型用隐式 LSODA"""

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

info = dp.nodes.ZBKE.INFO['ZBKE_model']
# 状态按变量分段排列，先 n_node 个节点的第一个变量，再第二个变量，所以用外积
y0 = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()

# 该模型强刚性，显式 RK4 要把步长压到 0.0002 才稳定，不现实。
# 这里用隐式 LSODA，自动处理刚性，步长可以保持正常量级。
sol = dp.solve(dp.nodes.ZBKE_model, (0., 100.0), y0, (0., 0.), method=info['method'])

series = sol.y[:n_node]
lo = float(series.min())
hi = float(series.max())
spread = float(np.max(np.abs(series[:, -1] - series[0, -1])))
print(f'ZBKE_model: 状态 u 范围 {lo:.3f} 到 {hi:.3f}，末态节点间最大差 {spread:.2e}')

fig, ax = plt.subplots(figsize=(8, 3.5))
for i in range(n_node):
    ax.plot(sol.t, series[i], lw=0.8, label='节点 %d' % i)
ax.set_xlabel('时间 t')
ax.set_ylabel('状态 u')
ax.legend(fontsize=8, ncol=n_node)
fig.tight_layout()
plt.show()
