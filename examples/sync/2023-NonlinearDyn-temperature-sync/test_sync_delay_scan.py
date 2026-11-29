# encoding: utf-8
"""带传导延迟的无标度 HH 网络，扫描延迟对同步的影响。

复现延迟扫描：固定同一个无标度拓扑，逐个延迟时间 tau 跑一次完整网络，
记录 Kuramoto 序参量和同步因子，看群体同步随延迟怎样交替变化。
单次网络整体放进一个 numba 函数，再用 prange 把多个延迟分到多线程并行，
不反复进出 Python，也不启动多进程。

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
from numba import njit, prange
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

dt = 0.01
n_node = 100
I_ext = 20.0
max_spikes = 1000

# 同一个无标度拓扑，所有 tau 复用
pre_ids, post_ids, weights = dp.scale_free(
    n_node, n_init=5, n_add=2, seed=3, weight=0.1)


@njit(cache=True)
def run_tau(delay_n, init_seed):
    """对一个延迟步数跑完整网络，返回 (同步因子, Kuramoto 序参量)。"""
    np.random.seed(init_seed)

    # 随机初始状态，V 在 -0.3 到 0.3，三个门控在 0 到 1
    y = np.empty(4 * n_node)
    for i in range(n_node):
        y[i] = np.random.uniform(-0.3, 0.3)
        y[n_node + i] = np.random.uniform(0., 1.)
        y[2 * n_node + i] = np.random.uniform(0., 1.)
        y[3 * n_node + i] = np.random.uniform(0., 1.)

    # HH 参数，命名清楚，只把外部电流设为 20
    g_Na, g_K, g_L = 120., 36., 0.3
    E_Na, E_K, E_L = 50., -77., -54.4
    C_m = 1.0

    zero_n = np.zeros(n_node)
    zero_cpl = (zero_n, zero_n, zero_n, zero_n)
    delay_buf, delay_pos = dp.make_delay_buf(delay_n, n_node)

    t = 0.0

    # 阶段一：10000 步无耦合去瞬态
    for step in range(10000):
        y = dp.Euler(dp.HH_model, t, y, dt, zero_cpl,
                     g_Na, g_K, g_L, E_Na, E_K, E_L, C_m, I_ext)
        t += dt

    # 阶段二：50000 步带延迟耦合
    for step in range(50000):
        pre_v = dp.delayer(y[:n_node], delay_buf, delay_pos, delay_n)
        i_syn = dp.synapse_sigmoidal_coupling(
            t, pre_v, y[:n_node], pre_ids, post_ids, weights)
        y = dp.Euler(dp.HH_model, t, y, dt, (i_syn, zero_n, zero_n, zero_n),
                     g_Na, g_K, g_L, E_Na, E_K, E_L, C_m, I_ext)
        t += dt

    # 阶段三：200000 步记录，收集峰值并在线累加同步因子
    flag = np.zeros(n_node, np.int64)
    flaglaunch = np.zeros(n_node, np.int64)
    firing_time = np.zeros(n_node)
    spike_times = np.full((n_node, max_spikes), np.nan)
    spike_counts = np.zeros(n_node, np.int64)
    up = np.zeros(2)
    down = np.zeros((n_node, 2))

    n_record = 200000
    for step in range(n_record):
        pre_v = dp.delayer(y[:n_node], delay_buf, delay_pos, delay_n)
        i_syn = dp.synapse_sigmoidal_coupling(
            t, pre_v, y[:n_node], pre_ids, post_ids, weights)
        y = dp.Euler(dp.HH_model, t, y, dt, (i_syn, zero_n, zero_n, zero_n),
                     g_Na, g_K, g_L, E_Na, E_K, E_L, C_m, I_ext)

        v = y[:n_node]
        dp.spikes_eval(t, v, 0.0, -10.0, flag, flaglaunch, firing_time)
        dp.record_spike_times(t, flaglaunch, spike_times, spike_counts, max_spikes)
        dp.sync_factor_update(v, up, down)
        t += dt

    chi = dp.sync_factor_value(up, down, n_record)
    mean_kop = dp.calculate_kuramoto(spike_times, dt, 10)[0]
    return chi, mean_kop


@njit(parallel=True, cache=True)
def run_all(delay_ns, init_seeds):
    """所有延迟并行跑，prange 把每个延迟分到独立线程，返回两个结果数组。

    每个迭代的缓冲都在 run_tau 内部分配，线程之间不共享可写状态，
    所以没有数据竞争，可以安全并行。
    """
    n_tau = delay_ns.size
    chi_all = np.zeros(n_tau)
    kop_all = np.zeros(n_tau)
    for k in prange(n_tau):
        chi_all[k], kop_all[k] = run_tau(delay_ns[k], init_seeds[k])
    return chi_all, kop_all


tau_list = np.arange(0.01, 30.0, 0.5)
delay_ns = np.array([max(1, int(tau / dt)) for tau in tau_list], np.int64)
init_seeds = np.arange(100, 100 + tau_list.size, dtype=np.int64)

chi_list, kop_list = run_all(delay_ns, init_seeds)
for k, tau in enumerate(tau_list):
    print('tau = %5.2f，同步因子 %.4f，KOP %.4f' %
          (tau, chi_list[k], kop_list[k]))

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(tau_list, chi_list, 'o-', ms=3, color='tab:blue')
axes[0].set_ylabel('同步因子')
axes[0].set_title('同步随传导延迟的变化')
axes[1].plot(tau_list, kop_list, 's-', ms=3, color='tab:red')
axes[1].set_xlabel('延迟 tau')
axes[1].set_ylabel('Kuramoto 序参量')
fig.tight_layout()
plt.show()
