# encoding: utf-8
"""diffusion_coupling 示例：12 个 FHN 节点环形电扩散耦合"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

n_node = 12

node = dp.nodes.FHN.INFO['FHN_model']
cpl = dp.couples.diffusion.INFO
# 扩散只有一个参数 D，和函数签名同名同默认值，统一从 params 字典取
D = cpl['params']['D']

# 状态按变量分段排列，先 n_node 个节点的 v，再 n_node 个节点的 weights
y = np.outer(np.array(node['y0']), np.ones(n_node)).ravel()

# 环形邻接，每个节点连上下一个节点，每条边两个方向各一条
idx = np.arange(n_node)
nxt = (idx + 1) % n_node
pre_ids = np.r_[idx, nxt]
post_ids = np.r_[nxt, idx]
weights = np.ones(2 * n_node)

dt = 0.05
steps = 2000
series = np.zeros((steps, n_node))
t = 0.
for k in range(steps):
    # 扩散只作用在膜电位上，所以取 y 的前 n_node 个
    I = dp.diffusion_coupling(t, y[:n_node], pre_ids, post_ids, weights, D)
    # 耦合电流必须传，FHN 的四个模型参数用签名默认值
    y = dp.RK4(dp.FHN_model, t, y, dt, (I, 0.))
    series[k] = y[:n_node]
    t += dt

lo = float(series.min())
hi = float(series.max())
spread = float(np.max(np.abs(series[-1] - series[-1].mean())))
check = float(np.abs(dp.diffusion_coupling(0., y[:n_node], pre_ids, post_ids, weights, D).sum()))
print(f'diffusion_coupling: v 范围 {lo:.3f} 到 {hi:.3f}，'
      f'末态节点偏离均值 {spread:.2e}，当前耦合电流总和 {check:.2e}')

fig, ax = plt.subplots(figsize=(8, 3.5))
for i in range(n_node):
    ax.plot(np.arange(steps) * dt, series[:, i], lw=0.7)
ax.set_xlabel('时间 t')
ax.set_ylabel('膜电位 v')
ax.set_title('12 节点环形扩散耦合，D = %.2f' % D)
fig.tight_layout()
plt.show()
