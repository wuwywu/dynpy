# encoding: utf-8
"""synapse_sigmoidal_coupling 示例：门控函数随突触前膜电位的变化"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

cpl = dp.couples.synapse_sigmoidal.INFO
e = cpl['params']['e']
theta = cpl['params']['theta']
epsi = cpl['params']['epsi']

# 一条边，前节点膜电位从 -80 扫到 20，后节点停在 -60
pre_v = np.arange(-80., 21., 1.0)
n_node = pre_v.size
post_v = np.full(n_node, -60.0)
pre_ids = np.arange(n_node)
post_ids = np.arange(n_node)
weights = np.ones(n_node)

gate = 1. / (1. + np.exp(-epsi * (pre_v - theta)))
I = np.array([
    dp.synapse_sigmoidal_coupling(0., pre_v, post_v, pre_ids, post_ids, weights,
                                  e=e, theta=theta, epsi=epsi)[i]
    for i in range(n_node)
])

print(f'synapse_sigmoidal_coupling: theta = {theta:g} 处门控 {gate[np.argmin(np.abs(pre_v - theta))]:.3f}，'
      f'门控从 {gate.min():.4f} 变到 {gate.max():.4f}，'
      f'电流从 {I.min():.3f} 变到 {I.max():.3f}')

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].plot(pre_v, gate, lw=1.2)
axes[0].axvline(theta, ls=':', color='gray')
axes[0].set_xlabel('突触前膜电位')
axes[0].set_ylabel('门控 s')
axes[0].set_title('s = 1/(1+exp(-%.0f(V - %.0f)))' % (epsi, theta))

axes[1].plot(pre_v, I, lw=1.2, color='C1')
axes[1].set_xlabel('突触前膜电位')
axes[1].set_ylabel('突触后电流 I')
axes[1].set_title('后节点固定在 -60，e = %.0f' % e)
fig.tight_layout()
plt.show()
