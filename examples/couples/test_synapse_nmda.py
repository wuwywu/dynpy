# encoding: utf-8
"""synapse_nmda 示例：镁阻滞的电压依赖，以及逐边电导与瞬时核两种写法"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

edge = dp.couples.synapse_nmda.INFO['synapse_nmda_coupling']
inst = dp.couples.synapse_nmda.INFO['synapse_nmda_instant_coupling']

tau_NMDA = edge['params']['tau_NMDA']
Mg = edge['params']['Mg']
a = edge['params']['a']

# 左图：镁阻滞因子随突触后膜电位变化
V = np.arange(-80., 21., 1.0)
mg = 1. / (1. + Mg * np.exp(-a * V))
print(f'镁阻滞: mg(-60) = {mg[np.argmin(np.abs(V - (-60)))]:.4f}，'
      f'mg(0) = {mg[np.argmin(np.abs(V - 0))]:.4f}，'
      f'mg(20) = {mg[np.argmin(np.abs(V - 20))]:.4f}')

# 右图：一条边，t = 0 放电一次，两种写法给出的电流
pre_ids = np.array([0])
post_ids = np.array([0])
weights = np.array([1.0])
post_v = np.array([-60.0])

dt = 0.05
steps = 801
times = np.arange(steps) * dt

g = np.array([float(edge['init']['g'])])
g_hist = np.zeros(steps)
I_edge = np.zeros(steps)
for k in range(steps):
    spike = np.array([1.0]) if k == 0 else np.array([0.0])
    I_edge[k] = dp.synapse_nmda_coupling(times[k], spike, post_v, g, dt,
                                         pre_ids, post_ids, weights)[0]
    g_hist[k] = g[0]

pre_times = np.array([0.0])
I_inst = np.array([
    dp.synapse_nmda_instant_coupling(t, pre_times, post_v, pre_ids, post_ids, weights)[0]
    for t in times
])

g40 = float(g_hist[int(round(40.0 / dt))])
print(f'首次放电后 g 峰值 {g_hist.max():.4f}，t = 40 时 g = {g40:.4f}，'
      f'按 exp(-40/{tau_NMDA:g}) = {np.exp(-40 / tau_NMDA):.4f}')
# 瞬时核在 t = 0 时还按 dt_since > 0 判为未放电，逐边版第一步就注入，
# 所以从第二步起两边才对齐
print(f'从第二步起两种写法电流最大差 {np.abs(I_edge[1:] - I_inst[1:]).max():.2e}')

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].plot(V, mg, lw=1.2)
axes[0].set_xlabel('突触后膜电位')
axes[0].set_ylabel('镁阻滞因子')
axes[0].set_title('Mg = %.1f, a = %.3f' % (Mg, a))

axes[1].plot(times, I_edge, lw=1.2, label='逐边电导')
axes[1].plot(times, I_inst, lw=0.9, ls='--', label='瞬时核')
axes[1].set_xlabel('时间 t')
axes[1].set_ylabel('突触后电流 I')
axes[1].set_title('t = 0 放电一次，tau_NMDA = %.0f' % tau_NMDA)
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
