# encoding: utf-8
"""alpha 型化学突触，稀疏边表存储。

模型
----
前节点放电后，突触后电导按 alpha 核演化，峰值出现在放电后 tau_syn 时刻：

    alpha(t) = (t - t_pre) / tau_syn * exp(-(t - t_pre) / tau_syn)
    I_i = sum_{j -> i} w_ji * alpha(t - t_pre_j) * (e - V_i)

t_pre_j 是前节点 j 最近一次放电的时刻，由事件函数记录。
e 是突触平衡电位，兴奋性取正、抑制性取负。

稀疏存储
--------
只存长度 E 的边表 pre_ids / post_ids / weights，用 np.bincount 聚合，
不构造 n_node x n_node 稠密矩阵。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'synapse_alpha',
    'params': {'tau_syn': 2.0, 'e': 0.0},
    'sparse': ['pre_ids', 'post_ids', 'weights'],
    'returns': '长度 n_node 的突触电流',
    'init': {'pre_times': -1e9},
    'init_note': ('放电时刻的推荐初值 -1e9，形状是 (n_node,)，用 np.full(n_node, -1e9) 铺开。'
                  '核里 t - t_pre 极大，exp 下溢到 0，等价于还没放过电。'
                  '沿用 0 初值也能跑，但前几毫秒会有一点虚假的突触电流。'),
}


@njit(cache=True)
def synapse_alpha_coupling(t, pre_times, post_v, pre_ids, post_ids, weights,
                           tau_syn=2.0, e=0.0):
    """alpha 化学突触，返回每个突触后节点收到的电流。

    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。这里真的要用到，alpha 核随放电间隔变化。
    pre_times : ndarray, shape (n_node,)
        每个节点的最近一次放电时刻，未放过电的保持初始值。
        由事件函数写入，不需要额外状态。
    post_v : ndarray, shape (n_node,)
        突触后节点的膜电位。
    pre_ids : ndarray of int, shape (E,)
        每条边的源节点编号。
    post_ids : ndarray of int, shape (E,)
        每条边的目标节点编号。
    weights : ndarray, shape (E,)
        每条边的权重，正负决定兴奋还是抑制。
    tau_syn : float
        突触时间常数，默认 2.0，单位与 t 一致。alpha 核的峰值在 t_pre + tau_syn，
        峰值高度 1/e 约 0.368，整体宽度约 4 tau_syn。
    e : float
        突触平衡电位，默认 0.0。比突触后静息电位高就是兴奋性（正电流），
        低就是抑制性（负电流）。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时在末尾不用再写参数，要改参数时在末尾按位置加。

    返回
    ----
    ndarray, shape (n_node,)
        每个突触后节点的突触电流，加到导数对应分量上。

    注意
    ----
    t 小于 pre_times 时 alpha 核为负，表示还没到放电时刻。
    正常用法是每步先积分节点、再调用事件函数更新时间、最后算耦合，
    顺序颠倒会用到上一步的放电时刻。
    """
    n_node = post_v.size

    alpha = (t - pre_times) / tau_syn * np.exp((pre_times - t) / tau_syn)
    currents = weights * alpha[pre_ids] * (e - post_v[post_ids])

    return np.bincount(post_ids, weights=currents, minlength=n_node)
