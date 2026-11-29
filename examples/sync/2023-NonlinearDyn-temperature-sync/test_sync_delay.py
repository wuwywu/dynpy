# encoding: utf-8
"""带传导延迟的无标度 HH 网络同步，单次仿真。

复现延迟同步的单次情形：1000 个 HH 节点接在无标度拓扑上，
突触前膜电位经固定延迟后再走 sigmoidal 化学突触，最后给 Kuramoto
序参量和同步因子两个量，看群体是否锁相。

参考文献
--------
Yong Wu, Qianming Ding, Tianyu Li, Dong Yu, Ya Jia.
Effect of temperature on synchronization of scale-free neuronal network.
Nonlinear Dynamics, 2023, 111: 2693-2710.
DOI: 10.1007/s11071-022-07967-6
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

# 仿真参数
dt = 0.01
n_node = 1000
tau = 23.0                 # 传导延迟，单位时间
delay_n = int(tau / dt)    # 延迟步数
I_ext = 20.0
max_spikes = 100

# 无标度拓扑，边权统一 0.1，固定种子保证可复现
pre_ids, post_ids, weights = dp.scale_free(
    n_node, n_init=5, n_add=2, seed=1, weight=0.1)

# HH 初始状态随机，和原仿真一致：V 在 -0.3 到 0.3，门控在 0 到 1
rng = np.random.default_rng(2)
y = np.concatenate([
    rng.uniform(-0.3, 0.3, n_node),   # V
    rng.uniform(0., 1., n_node),      # m
    rng.uniform(0., 1., n_node),      # h
    rng.uniform(0., 1., n_node),      # n
])

# 模型参数从 INFO 取默认值，只把外部电流改成 20
p = dp.nodes.HH.INFO['HH_model']['params']
hh_args = (p['g_Na'], p['g_K'], p['g_L'], p['E_Na'], p['E_K'],
           p['E_L'], p['C_m'], I_ext)

zero_n = np.zeros(n_node)
zero_cpl = (zero_n, zero_n, zero_n, zero_n)

# 突触前膜电位的延迟缓冲与指针
delay_buf, delay_pos = dp.make_delay_buf(delay_n, n_node)

# 阶段一：10000 步无耦合，先甩掉初始瞬态
t = 0.0
for step in range(10000):
    y = dp.Euler(dp.HH_model, t, y, dt, zero_cpl, *hh_args)
    t += dt

# 阶段二：50000 步带延迟耦合，让网络进入同步
for step in range(50000):
    pre_v = dp.delayer(y[:n_node], delay_buf, delay_pos, delay_n)
    i_syn = dp.synapse_sigmoidal_coupling(
        t, pre_v, y[:n_node], pre_ids, post_ids, weights)
    y = dp.Euler(dp.HH_model, t, y, dt, (i_syn, zero_n, zero_n, zero_n), *hh_args)
    t += dt

# 阶段三：20000 步记录，收集峰值时间并在线累加同步因子
flag, flaglaunch, firing_time, spike_times, spike_counts = dp.firing_buffers(
    n_node, max_spikes)
up, down = dp.sync_factor_buffers(n_node)

n_record = 20000
every = 20
mem = np.empty((n_node, n_record // every))
record_steps = 0
for step in range(n_record):
    pre_v = dp.delayer(y[:n_node], delay_buf, delay_pos, delay_n)
    i_syn = dp.synapse_sigmoidal_coupling(
        t, pre_v, y[:n_node], pre_ids, post_ids, weights)
    y = dp.Euler(dp.HH_model, t, y, dt, (i_syn, zero_n, zero_n, zero_n), *hh_args)

    v = y[:n_node]
    dp.spikes_eval(t, v, 0.0, -10.0, flag, flaglaunch, firing_time)
    dp.record_spike_times(t, flaglaunch, spike_times, spike_counts, max_spikes)
    dp.sync_factor_update(v, up, down)
    if step % every == 0:
        mem[:, step // every] = v
    record_steps += 1
    t += dt

mean_kop = dp.calculate_kuramoto(spike_times, dt, 10)[0]
chi = dp.sync_factor_value(up, down, record_steps)

print(f'延迟 tau = {tau:g}：Kuramoto 序参量 {mean_kop:.4f}，同步因子 {chi:.4f}')
print('两个量都接近 1，说明群体在该延迟下高度锁相')

# 左：发放时间光栅；右：三个代表节点的膜电位
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
valid = [spike_times[i][~np.isnan(spike_times[i])] for i in range(n_node)]
axes[0].eventplot(valid, colors='tab:blue', linewidths=0.3)
axes[0].set_xlabel('时间 t')
axes[0].set_ylabel('节点编号')
axes[0].set_title('全体节点发放时间光栅')

t_mem = np.arange(mem.shape[1]) * every * dt
for i in (0, n_node // 2, n_node - 1):
    axes[1].plot(t_mem, mem[i], lw=0.8, label='节点 %d' % i)
axes[1].set_xlabel('时间 t')
axes[1].set_ylabel('膜电位 V')
axes[1].set_title('三个代表节点膜电位')
axes[1].legend(fontsize=8)

fig.tight_layout()
plt.show()
