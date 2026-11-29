# encoding: utf-8
"""synapse_alpha_coupling 示例：3 个前节点同时放电，看 alpha 核与突触电流"""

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

cpl = dp.couples.synapse_alpha.INFO
tau_syn = cpl['params']['tau_syn']
e = cpl['params']['e']
init = cpl['init']['pre_times']

# 三个前节点都在 t = 0 放过一次电，突触后停在 -60
pre_times = np.full(n_node, 0.0)
post_v = np.full(n_node, -60.0)

pre_ids = np.arange(n_node)
post_ids = np.arange(n_node)
weights = np.ones(n_node)

times = np.arange(0., 30., 0.1)
currents = np.array([
    dp.synapse_alpha_coupling(t, pre_times, post_v, pre_ids, post_ids, weights,
                              tau_syn=tau_syn, e=e)[0]
    for t in times
])

peak = float(currents.max())
peak_t = float(times[int(currents.argmax())])
print(f'synapse_alpha_coupling: tau_syn = {tau_syn}，电流峰值 {peak:.4f} 出现在 t = {peak_t:.1f}，'
      f'1/e = {np.exp(-1):.4f}')

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(times, currents, lw=1.2)
ax.axvline(tau_syn, ls=':', color='gray')
ax.axhline(np.exp(-1), ls=':', color='gray')
ax.set_xlabel('时间 t')
ax.set_ylabel('突触后电流 I')
ax.set_title('alpha 核，前节点 t = 0 放电，tau_syn = %.1f' % tau_syn)
fig.tight_layout()
plt.show()

# 参考：未放电时把 pre_times 保持推荐初值，不会注入电流
I_idle = dp.synapse_alpha_coupling(10., np.full(n_node, init), post_v, pre_ids, post_ids,
                                   weights, tau_syn=tau_syn, e=e)
print(f'未放电节点保持 pre_times = {init:g}，电流 {np.abs(I_idle).max():.2e}')
