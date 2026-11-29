# encoding: utf-8
"""Izhikevich 节点，二变量简化神经元模型。

模型
----
    dV/dt = 0.04*V^2 + 5*V - u + 140 + I_ext + I_cpl_V
    du/dt = a*(b*V - u) + I_cpl_u

V 是膜电位，u 是恢复变量。这个模型只有两个变量，
却能复现规则放电、簇放电、混沌等多种放电模式。
放电是阈值事件，不体现在连续导数里，由 spikes_eval_Iz 单独做复位。

状态布局
--------
    N_vars = 2，y 的长度为 2N
    y[:n_node]   V
    y[n_node:]   u

参数个数
--------
    Iz_model 6 个，spikes_eval_Iz 3 个，见各自函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'Iz_model': {
        'name': 'Iz',
        'n_state': 2,
        'state': ['V', 'u'],
        'params': {'a': 0.02, 'b': 0.2, 'c': -65.0, 'd': 8.0, 'thresh': 30.0, 'I_ext': 10.0},
        'y0': [-65.0, -13.0],
        'method': 'LSODA',
    },
    'spikes_eval_Iz': {
        'name': 'spikes_eval_Iz',
        'n_state': 2,
        'state': ['V', 'u'],
        'params': {'thresh': 30.0, 'c': -65.0, 'd': 8.0},
        'y0': None,
        'flaglaunch': 'np.zeros(n_node)',
        'firingTime': 'np.zeros(n_node)',
        'method': 'event',
    },
}

@njit(cache=True)
def Iz_model(t, y, I_cpl=(0., 0.), a=0.02, b=0.2, c=-65., d=8., thresh=30., I_ext=10.):
    """Izhikevich 节点在某一时刻的导数。

    签名满足 fun(t, y, *args) 约定，可直接交给 solve_ivp 或定步长算法。
    该模型含 V^2 项，V 偏大时增长很快，solve_ivp 建议用 LSODA。
    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。模型自治，导数不显含 t。
    y : ndarray, shape (2N,)
        展平状态，前 n_node 个是 V，后 n_node 个是 u。
    I_cpl : tuple 或 ndarray
        外部耦合电流，两个分量依次对应 V、u。
    a : float
        恢复变量 u 的时间尺度，默认 0.02。
    b : float
        恢复变量 u 对 V 的耦合强度，默认 0.2。
    c : float
        发放后 V 的复位电位，默认 -65。
    d : float
        发放后 u 的复位增量，默认 8。
    thresh : float
        发放阈值，供 spikes_eval_Iz 使用，不参与连续导数，默认 30。
    I_ext : float
        恒定外部激励电流，默认 10。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(Iz_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    单节点初值，顺序是 (V, u)：
        y0 = np.array([-65., -13.])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([-65., -13.]), np.ones(n_node)).ravel()
    u 的初值取 b*V，即 0.2*(-65) = -13，可以少一段启动瞬态。

    重要：这个模型必须配合事件复位。
    V 超过 thresh 后不会自己回落，连续积分会因 V^2 项迅速发散到 NaN。
    长时演化要每步调用 spikes_eval_Iz，直接传展平的 y，不用 reshape：
        spikes_eval_Iz(t, y, flaglaunch, firingTime)
    只做短时观察可以直接积分，不会碰到阈值。

    返回
    ----
    ndarray, shape (2N,)
        导数，前 n_node 个是 dV/dt，后 n_node 个是 du/dt。
    """
    n = y.size // 2
    V = y[:n]
    u = y[n:]

    res = np.zeros_like(y)

    # dV/dt = 0.04*V^2 + 5*V - u + 140 + I_ext + 耦合电流
    res[:n] = 0.04 * V * V + 5 * V - u + 140 + I_ext + I_cpl[0]

    # du/dt = a*(b*V - u) + 耦合电流
    res[n:] = a * (b * V - u) + I_cpl[1]

    return res


@njit(cache=True)
def spikes_eval_Iz(t, y, flaglaunch, firingTime, thresh=30., c=-65., d=8.):
    """检测 Izhikevich 节点的放电，并执行复位。

    这是事件处理函数，不是 ODE 右端函数，所以要单独调用。
    典型用法是每积分一步后调用一次，把超过阈值的节点拉回复位电位。
    参数顺序、名称、用法都与内核一致：t 在前，展平的 y 在后，事件参数带默认值。

    参数
    ----
    t : float
        当前时间，写入放电时刻记录。
    y : ndarray, shape (2N,)
        展平状态，前 n_node 个是膜电位 V，后 n_node 个是恢复变量 u。
        与内核收到的是同一个数组，函数原地修改它，不需要 reshape。
    flaglaunch : ndarray, shape (n_node,)
        放电标记，原地写入。1 表示该节点本步发放，0 表示未发放。
    firingTime : ndarray, shape (n_node,)
        放电时刻，原地写入。未发放的节点保留原值。
    thresh : float
        发放阈值，膜电位超过它就判为发放，默认 30.0。
    c : float
        发放后膜电位复位值，默认 -65.0。
    d : float
        发放后恢复变量增量，默认 8.0。

    这三个事件参数与 INFO 里 spikes_eval_Iz 的 params 同名同值，
    也和内核签名里的 thresh、c、d 一致，全用默认时调用处不用再写。

    返回
    ----
    None
        结果全部通过 y、flaglaunch、firingTime 原地返回。

    注意
    ----
    y 的形状是展平的一维 (2N,)，与内核一致；
    不要传 (2, n_node) 的数组，否则前后两段的切分会错位。
    实现是逐节点单循环，不产生 np.where 索引和数组乘法的临时对象，
    每步调用没有分配开销，与通用 spikes_eval 的写法保持一致。
    """
    n = y.size // 2

    # 逐节点单循环，零临时数组。先清上一步标记，超过阈值就标记、记时刻、复位 V、加 u
    for i in range(n):
        flaglaunch[i] = 0
        if y[i] > thresh:
            flaglaunch[i] = 1
            firingTime[i] = t
            y[i] = c
            y[n + i] += d
