# encoding: utf-8
"""synapse_exp_coupling 示例：一段放电脉冲结束后电导的指数衰减"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

cpl = dp.couples.synapse_exp.INFO
tau_syn = cpl['params']['tau_syn']
e = cpl['params']['e']
g_max = cpl['params']['g_max']

# 一条边，前节点在开头 1 个时间单位内持续发放，后节点固定在 -60。
# 放电标志要拉成一段，单步的脉冲只积到 g_max*dt，电流会明显偏小。
pre_ids = np.array([0])
post_ids = np.array([0])
weights = np.array([1.0])
post_v = np.array([-60.0])

dt = 0.1
steps = 400
pulse_steps = int(round(1.0 / dt))
g = np.array([float(cpl['init']['g'])])
g_hist = np.zeros(steps)
I_hist = np.zeros(steps)

for k in range(steps):
    spike = np.array([1.0]) if k < pulse_steps else np.array([0.0])
    dg, I = dp.synapse_exp_coupling(0., spike, post_v, g, pre_ids, post_ids, weights,
                                    tau_syn=tau_syn, e=e, g_max=g_max)
    g = g + dg * dt
    g_hist[k] = g[0]
    I_hist[k] = I[0]

times = np.arange(steps) * dt
peak_idx = int(g_hist.argmax())
tau_idx = peak_idx + int(round(tau_syn / dt))
ratio = float(g_hist[tau_idx] / g_hist[peak_idx])
print(f'synapse_exp_coupling: g_max = {g_max:g}，tau_syn = {tau_syn:g}，'
      f'脉冲持续 1 个时间单位后 g 峰值 {g_hist[peak_idx]:.4f}')
print(f'峰值再过一个 tau 后剩 {ratio:.4f}，1/e = {np.exp(-1):.4f}，'
      f'差 {abs(ratio - np.exp(-1)):.4f} 来自 dt = {dt:g} 的欧拉离散')
print(f'电流峰值 {I_hist.max():.3f}')

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(times, g_hist, lw=1.2, label='电导 g')
ax.plot(times, I_hist / abs(I_hist.max()), lw=1.0, ls='--', label='电流 I（归一化）')
ax.axvline(times[peak_idx] + tau_syn, ls=':', color='gray')
ax.axhline(g_hist[peak_idx] * np.exp(-1), ls=':', color='gray')
ax.set_xlabel('时间 t')
ax.set_ylabel('电导与电流')
ax.set_title('指数衰减突触，前节点发放 1 个时间单位')
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
