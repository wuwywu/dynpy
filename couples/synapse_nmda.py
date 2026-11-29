# encoding: utf-8
"""NMDA 受体突触，稀疏边表存储，带电压依赖的镁阻滞。

两种写法
--------
一、逐边电导，电导在函数内部就地更新，外面只要多给一个 dt：

    I = synapse_nmda_coupling(t, spike, V, g, dt, pre_ids, post_ids, weights)

调用一次，g 就被往前推一步，返回的是这一步的电流。外面不用算 dg，
不用自己写 g += dt * dg。

二、瞬时核，连 g 都不要，只要每个节点的最近放电时刻：

    I = synapse_nmda_instant_coupling(t, pre_times, V, pre_ids, post_ids, weights)

第一种能叠加多次放电，第二种只记最近一次但完全无状态。

模型
----
两条公式一样，区别只在电导怎么来：

    g_e(t+dt) = g_e(t) * exp(-dt / tau_NMDA) + g_max * spike_{pre(e)}
    mg_block_i = 1 / (1 + Mg * exp(-a * V_i))
    I_i = sum_{e -> i} w_e * g_e * mg_block_i * (E - V_i)

电导更新用的是衰减加注入，不是显式欧拉。dt 再大也不会振荡，
指数项保证单调衰减。放电那一步先把 g 注入再算电流，所以放电当步就有输出。

镁阻滞在膜电位低时把通道关掉，电位升高才放开，所以 NMDA 电流
有明显的电压依赖，不能当成普通指数突触。阻滞因子作用在突触后一侧，
同一个节点上所有入边共用同一个 mg_block。

参考：Jahr & Stevens (1990), J. Neurosci. 10(6), 1830-1837。

稀疏存储
--------
边表 pre_ids、post_ids、weights，逐边电导版多一个长度 E 的 g，都是 O(E)，
不构造稠密矩阵。g 由调用方分配一次，之后每次调用原地改写。
"""

import numpy as np
from numba import njit

INFO = {
    'synapse_nmda_coupling': {
        'name': 'synapse_nmda（逐边电导，内部更新）',
        'params': {'tau_NMDA': 50.0, 'e': 0.0, 'g_max': 1.0, 'Mg': 1.0, 'a': 0.062},
        'sparse': ['pre_ids', 'post_ids', 'weights', 'g'],
        'returns': '长度 n_node 的突触电流，g 被原地更新',
        'init': {'g': 0.0},
        'init_note': ('每条边电导的推荐初值 0，形状是 (E,)，用 np.full(E, 0.0) 铺开，'
                      'E 是边数不是节点数。这个数组只分配一次，之后每次调用原地改写。'),
    },
    'synapse_nmda_instant_coupling': {
        'name': 'synapse_nmda（瞬时核）',
        'params': {'tau_NMDA': 50.0, 'e': 0.0, 'g_max': 1.0, 'Mg': 1.0, 'a': 0.062},
        'sparse': ['pre_ids', 'post_ids', 'weights', 'pre_times'],
        'returns': '长度 n_node 的突触电流',
        'init': {'pre_times': -1.0},
        'init_note': ('放电时刻的推荐初值 -1，形状是 (n_node,)，用 np.full(n_node, -1.0) 铺开。'
                      '必须是负数，设成 0 会被当成在 t=0 放过一次电，给出虚假电流。'),
    },
}


@njit(cache=True)
def synapse_nmda_coupling(t, pre_spike, post_v, g, dt, pre_ids, post_ids, weights,
                          tau_NMDA=50.0, e=0.0, g_max=1.0, Mg=1.0, a=0.062):
    """NMDA 突触，电导在函数内部推进一步，返回这一步的电流。

    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。本函数不含显式时间依赖，保留是为了和节点内核的调用顺序一致。
    pre_spike : ndarray, shape (n_node,)
        前节点发放标志，1 表示这一步刚发放，0 表示没有。由事件函数写入。
    post_v : ndarray, shape (n_node,)
        突触后节点的膜电位，镁阻滞由它决定。
    g : ndarray, shape (E,)
        每条边当前的突触电导。这是状态数组，调用方分配一次并一直传同一个对象，
        函数内部会原地改写它，向前推进 dt。不要每步新建。
    dt : float
        这一步的时间步长，单位与 tau_NMDA 一致。只影响衰减量，
        不影响放电瞬间注入多少电导。
    pre_ids : ndarray of int, shape (E,)
        每条边的源节点编号。
    post_ids : ndarray of int, shape (E,)
        每条边的目标节点编号。
    weights : ndarray, shape (E,)
        每条边的权重，正负决定兴奋还是抑制。
    tau_NMDA : float
        电导衰减时间常数，默认 50.0，单位与 t 和 dt 一致。50 是 NMDA 的典型值，
        比 AMPA 的 2 慢一个量级以上。
    e : float
        突触平衡电位，默认 0.0，单位 mV。注意膜电位正好等于它时电流为零。
    g_max : float
        每次放电给每条边增加的电导，默认 1.0，不是速率。放电那一步 g 直接加上它，
        之后按 exp(-dt/tau) 衰减。
    Mg : float
        镁离子浓度，默认 1.0，单位 mM。取 0 就退化成带状态衰减的普通指数突触。
    a : float
        镁阻滞的电压斜率，默认 0.062，单位 1/mV。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时在末尾不用再写参数，要改参数时在末尾按位置加。

    返回
    ----
    ndarray, shape (n_node,)
        每个突触后节点收到的突触电流，加到节点内核的 I_cpl 对应分量上。

    注意
    ----
    g 是原地更新的，调用一次就等于把电导往前推了 dt 一步，
    不要在返回后再自己加 dt 的量。
    电导按边存，长度是 E 不是 n_node。同一个前节点的不同连接独立衰减，
    一个后节点的多条入边在 bincount 里自动加起来。
    dt 远超 tau 时电导一步就衰减到零，这时候该缩小步长。
    """
    n_node = post_v.size

    # 先把这一步的电导衰减、注入放电，再算电流，放电当步就有输出
    g[:] = g * np.exp(-dt / tau_NMDA) + g_max * pre_spike[pre_ids]

    mg_block = 1. / (1. + Mg * np.exp(-a * post_v))
    currents = weights * g * mg_block[post_ids] * (e - post_v[post_ids])

    return np.bincount(post_ids, weights=currents, minlength=n_node)


@njit(cache=True)
def synapse_nmda_instant_coupling(t, pre_times, post_v, pre_ids, post_ids, weights,
                                  tau_NMDA=50.0, e=0.0, g_max=1.0, Mg=1.0, a=0.062):
    """NMDA 突触的瞬时核写法，不需要电导状态，返回每个节点的电流。

    这一版把电导直接写成时间的函数，用前节点最近一次放电时刻代替积分：

        g_j = g_max * exp(-(t - t_pre_j) / tau_NMDA)

    用法与 synapse_alpha_coupling 完全一样，不用分配 g，也不用管步长。
    区别是多次放电不能叠加，只记最近一次。

    参数
    ----
    t : float
        当前时间。
    pre_times : ndarray, shape (n_node,)
        每个节点的最近一次放电时刻。未放电的节点要设成负值（例如 -1），
        设成 0 会被当成在 t=0 时刻放过电，给出虚假的初始电导。
    post_v : ndarray, shape (n_node,)
        突触后节点的膜电位，镁阻滞由它决定。
    pre_ids : ndarray of int, shape (E,)
        每条边的源节点编号。
    post_ids : ndarray of int, shape (E,)
        每条边的目标节点编号。
    weights : ndarray, shape (E,)
        每条边的权重。
    tau_NMDA : float
        电导衰减时间常数，默认 50.0，单位与 t 一致。
    e : float
        突触平衡电位，默认 0.0，单位 mV。
    g_max : float
        放电瞬间的电导幅值，默认 1.0。
    Mg : float
        镁离子浓度，默认 1.0，单位 mM。
    a : float
        镁阻滞的电压斜率，默认 0.062，单位 1/mV。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时在末尾不用再写参数，要改参数时在末尾按位置加。

    返回
    ----
    ndarray, shape (n_node,)
        每个突触后节点收到的突触电流。

    注意
    ----
    pre_times 里未放电的节点必须是负数，条件 t - pre_times > 0 且 pre_times >= 0
    才计入，这样就去掉了 t=0 的虚假峰值。事件函数写放电时刻时如果初值是 0，
    调用前先把它改成 -1。
    """
    n_node = post_v.size

    dt_since = t - pre_times
    valid = (pre_times >= 0.) & (dt_since > 0.)
    g = np.where(valid, g_max * np.exp(-dt_since / tau_NMDA), 0.)
    mg_block = 1. / (1. + Mg * np.exp(-a * post_v))
    currents = weights * g[pre_ids] * mg_block[post_ids] * (e - post_v[post_ids])

    return np.bincount(post_ids, weights=currents, minlength=n_node)
