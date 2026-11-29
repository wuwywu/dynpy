# encoding: utf-8
"""sigmoidal 型化学突触，稀疏边表存储。

模型
----
前节点电位高时突触导通，低时截止，用一个 sigmoid 当门控：

    s_j = 1 / (1 + exp(-epsi * (V_j - theta)))
    I_i = sum_{j -> i} w_ji * s_j * (e - V_i)

epsi 越大门控越陡，epsi 趋于无穷时退化成 Heaviside 阶跃。
这个模型不需要放电事件，每个时间步直接由电位算，
所以是 stateless 的，不依赖放电时刻。

稀疏存储
--------
只存边表，用 np.bincount 聚合，不构造稠密矩阵。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'synapse_sigmoidal',
    'params': {'e': 0.0, 'theta': 0.0, 'epsi': 7.0},
    'sparse': ['pre_ids', 'post_ids', 'weights'],
    'returns': '长度 n_node 的突触电流',
    'init': {},
    'init_note': '无状态，不需要初值。门控每个时间步由前节点电位直接算。',
}


@njit(cache=True)
def synapse_sigmoidal_coupling(t, pre_v, post_v, pre_ids, post_ids, weights,
                               e=0.0, theta=0.0, epsi=7.0):
    """sigmoidal 化学突触，返回每个突触后节点收到的电流。

    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。这个模型不含时间，保留是为了和节点内核的调用顺序一致。
    pre_v : ndarray, shape (n_node,)
        突触前节点的膜电位，门控由它决定。
    post_v : ndarray, shape (n_node,)
        突触后节点的膜电位，驱动项由它决定。
    pre_ids : ndarray of int, shape (E,)
        每条边的源节点编号。
    post_ids : ndarray of int, shape (E,)
        每条边的目标节点编号。
    weights : ndarray, shape (E,)
        每条边的权重，正负决定兴奋还是抑制。
    e : float
        突触平衡电位，默认 0.0，单位 mV。
    theta : float
        门控阈值，默认 0.0，单位 mV。前节点电位高于它就是打开方向。
    epsi : float
        门控斜率，默认 7.0，单位 1/mV。7 大约对应 3 mV 内从关到开，
        想更接近阶跃就加大，想平滑就减小。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时在末尾不用再写参数，要改参数时在末尾按位置加。

    返回
    ----
    ndarray, shape (n_node,)
        每个突触后节点的突触电流。

    注意
    ----
    epsi 太大时 exp 会溢出成 inf，电流变成 0，表现是突触突然失效。
    前节点电位差超过 100 mV 时建议把 epsi 控制在 20 以内。
    """
    n_node = post_v.size

    s = 1. / (1. + np.exp(-epsi * (pre_v - theta)))
    currents = weights * s[pre_ids] * (e - post_v[post_ids])

    return np.bincount(post_ids, weights=currents, minlength=n_node)
