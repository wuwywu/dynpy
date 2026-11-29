# encoding: utf-8
"""指数衰减电导突触，稀疏边表存储，每条边一个电导状态。

模型
----
每条边有自己的电导 g_e，前节点放电时冲高，之后指数衰减：

    dg_e/dt = -g_e / tau_syn + g_max * spike_{pre(e)}
    I_i = sum_{e -> i} w_e * g_e * (e - V_i)

与 alpha 突触的区别：alpha 用解析核，只看最近一次放电时刻，不积分电导；
这里把电导当状态积分，能叠加多次放电，也更省一次 exp 计算。
AMPA 受体就是把 tau_syn 取 2 ms 的同一套公式，不需要另写内核。

稀疏存储
--------
边表 pre_ids / post_ids / weights 加每条边的电导 g，都是长度 E，
不构造 n_node x n_node 稠密矩阵。g 由调用方保存并逐步积分。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'synapse_exp',
    'params': {'tau_syn': 5.0, 'e': 0.0, 'g_max': 1.0},
    'sparse': ['pre_ids', 'post_ids', 'weights', 'g'],
    'returns': '(长度 E 的电导导数, 长度 n_node 的突触电流)',
    'init': {'g': 0.0},
    'init_note': ('每条边电导的推荐初值 0，形状是 (E,)，用 np.full(E, 0.0) 铺开，'
                  'E 是边数不是节点数。静息时没有突触输入，所以取 0。'),
}


@njit(cache=True)
def synapse_exp_coupling(t, pre_spike, post_v, g, pre_ids, post_ids, weights,
                         tau_syn=5.0, e=0.0, g_max=1.0):
    """指数衰减电导突触，返回电导导数与突触电流。

    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。电导积分不含显式时间，保留以对齐节点内核的调用顺序。
    pre_spike : ndarray, shape (n_node,)
        前节点的发放标志，1 表示这一步刚发放，0 表示没有。
        由事件函数写入，也可以直接用 flaglaunch。
    post_v : ndarray, shape (n_node,)
        突触后节点的膜电位。
    g : ndarray, shape (E,)
        每条边当前的突触电导，是状态变量，由调用方保存并在积分器里更新。
    pre_ids : ndarray of int, shape (E,)
        每条边的源节点编号。
    post_ids : ndarray of int, shape (E,)
        每条边的目标节点编号。
    weights : ndarray, shape (E,)
        每条边的权重，正负决定兴奋还是抑制。
    tau_syn : float
        电导衰减时间常数，默认 5.0，单位与 t 一致。取 2 就是 AMPA，
        取 50 以上接近 NMDA 的慢时间尺度（NMDA 还要额外加镁阻滞，见 synapse_nmda）。
    e : float
        突触平衡电位，默认 0.0，单位 mV。
    g_max : float
        每次放电给电导加的量，默认 1.0。实际强度还要乘边权 weights，
        所以调总强度优先调 g_max 或 weights 中的一个，不要同时调。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时在末尾不用再写参数，要改参数时在末尾按位置加。

    返回
    ----
    dg : ndarray, shape (E,)
        每条边电导的导数，交给步进器更新 g。
    I : ndarray, shape (n_node,)
        每个突触后节点收到的突触电流，加到导数对应分量上。

    注意
    ----
    g 的长度必须是边数 E，不是节点数 n_node。按边存电导才能让同一个前节点
    的不同连接独立衰减，共用一个后节点时也能分别累加。
    """
    n_node = post_v.size

    dg = -g / tau_syn + g_max * pre_spike[pre_ids]
    currents = weights * g * (e - post_v[post_ids])
    I = np.bincount(post_ids, weights=currents, minlength=n_node)

    return dg, I
