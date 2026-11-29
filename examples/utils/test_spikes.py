# encoding: utf-8
"""放电工具示例：6 个 FHN 节点跑一段，检测发放、记峰值时间，再算 ISI、CV、KOP 与极值。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

n_node = 6
info = dp.nodes.FHN.INFO['FHN_model']
y = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()
# 各节点初值微差，首峰时间不同；同参数无耦合时频率一样，相位差会保留得很小
y[:n_node] += np.linspace(-0.8, 0.8, n_node)

dt = 0.01
n_steps = 40000
max_spikes = 100
every = 50
dt_phase = dt

flag, flaglaunch, firingTime, spike_times, spike_counts = dp.firing_buffers(n_node, max_spikes)
wave = np.empty((n_node, n_steps // every))
# 在线同步因子累加器，和离线吃同一份降采样点，方便对比两种用法
up, down = dp.sync_factor_buffers(n_node)

for step in range(n_steps):
    t = step * dt
    # 模型参数全部用签名上的默认值，要改某个参数时在 RK4 末尾按位置加
    y = dp.RK4(dp.nodes.FHN_model, t, y, dt)
    # 这一步哪些节点刚跨过高阈值 0.5，降到低阈值 -0.5 以下才允许下一次
    dp.spikes_eval(t, y[:n_node], 0.5, -0.5, flag, flaglaunch, firingTime)
    dp.record_spike_times(t, flaglaunch, spike_times, spike_counts, max_spikes)
    if step % every == 0:
        wave[:, step // every] = y[:n_node]
        dp.sync_factor_update(y[:n_node], up, down)

isi = dp.calculate_isi(spike_times, spike_counts, n_node)
cv = dp.calculate_cv(spike_times, spike_counts, n_node)
mean_kop, kop, phase, peak_id, interval = dp.calculate_kuramoto(spike_times, dt_phase)
chi = dp.sync_factor(wave)
chi_online = dp.sync_factor_value(up, down, wave.shape[1])
peak_v, peak_i, trough_v, trough_i = dp.find_extrema(wave)

print('各节点发放次数', spike_counts)
print('各节点首峰时间', np.round(spike_times[:, 0], 2))
print('节点 0 的 ISI', isi[0][~np.isnan(isi[0])])
print('各节点 CV', np.round(cv, 4))
print('平均 KOP %.4f，有效区间 %.2f 到 %.2f' % (mean_kop, interval[0], interval[1]))
print('波形同步因子 %.4f，在线累加 %.4f，两种口径一致' % (chi, chi_online))

t_wave = np.arange(wave.shape[1]) * every * dt
peak_pos = peak_i[0][peak_i[0] >= 0]
trough_pos = trough_i[0][trough_i[0] >= 0]
t_kop = np.linspace(interval[0], interval[1], kop.size)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot(t_wave, wave[0], lw=0.8, label='膜电位 v')
ax[0].plot(t_wave[peak_pos], wave[0][peak_pos], 'ro', ms=3, label='局部峰')
ax[0].plot(t_wave[trough_pos], wave[0][trough_pos], 'bv', ms=3, label='局部谷')
ax[0].set_xlabel('时间 t')
ax[0].set_ylabel('膜电位 v')
ax[0].set_title('节点 0 波形与极值')
ax[0].legend(fontsize=8)

ax[1].bar(np.arange(isi[0].size), isi[0], color='tab:blue', alpha=0.7)
ax[1].set_xlabel('第几次间隔')
ax[1].set_ylabel('ISI')
ax[1].set_title('节点 0 的相邻峰间隔')

ax[2].plot(t_kop, kop, color='tab:red')
ax[2].set_xlabel('时间 t')
ax[2].set_ylabel('KOP')
ax[2].set_title('同步序参量，平均 %.3f' % mean_kop)

fig.tight_layout()
plt.show()
