# encoding: utf-8
"""电扩散耦合（拉普拉斯型），稀疏边表存储。

模型
----
每条有向边 j -> i 把前节点的电位差注入后节点：

    I_i = D * sum_{j -> i} w_ji * (x_j - x_i)

D 是整体耦合强度，weights 是单边权重数组。等价于图拉普拉斯 L = K - W 作用在 x 上，
K 是加权度矩阵。无向网络要存两个方向的两条边，本函数不做对称化。

这是 1.0 的 electr 耦合与废弃版 electrical 的稀疏化写法：
废弃版按边算 g * (pre_v - post_v)，这里改成一次把所有边加起来。

稀疏存储
--------
不构造 n_node x n_node 稠密矩阵，只存长度 E 的边表：

    pre_ids  : 每条边的源节点编号
    post_ids : 每条边的目标节点编号
    weights  : 每条边的权重

聚合用 np.bincount，复杂度 O(n_node + E)。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'diffusion',
    'params': {'D': 0.5},
    'sparse': ['pre_ids', 'post_ids', 'weights'],
    'returns': '长度 n_node 的耦合电流（只含这一个分量）',
    'init': {},
    'init_note': '无状态，不需要初值。x 直接用节点当前的那个分量，例如 y[:n_node]。',
}


@njit(cache=True)
def diffusion_coupling(t, x, pre_ids, post_ids, weights, D=0.5):
    """电扩散耦合，返回每个节点收到的耦合电流。

    参数
    ----
    t : float
        当前时间。扩散不显含时间，这里保留是为了和节点内核的调用顺序一致。
    x : ndarray, shape (n_node,)
        参与耦合的状态分量，通常是膜电位。不是展平的全部状态，
        调用方要先自己取分量，例如 y[:n_node]。
    pre_ids : ndarray of int, shape (E,)
        每条边的源节点编号。
    post_ids : ndarray of int, shape (E,)
        每条边的目标节点编号。
    weights : ndarray, shape (E,)
        每条边的权重，负值表示抑制。
    D : float, 默认 0.5
        整体耦合强度。物理上对应扩散系数或电导，
        它和单边权重相乘，所以二者只需要一个给绝对量。

    返回
    --------
    ndarray, shape (n_node,)
        每个节点收到的耦合电流。直接加到导数对应分量上，
        例如 res[:n_node] += I_cpl[0]。

    注意
    --------
    x 必须是某个分量的一维数组，长度 n_node 与 post_ids 的最大值加一相符。
    无向网络每条边要存两次（j->i 和 i->j），否则只有一半节点收到电流。

    取值方式
    --------
    参数名和 INFO 里 params 字典的键、默认值完全一致：

        D = dp.couples.diffusion.INFO['params']['D']
        I = dp.diffusion_coupling(t, x, pre_ids, post_ids, weights, D=D)

    也可以省略 D，用签名里的默认值 0.5。
    """
    n_node = x.size
    currents = weights * (x[pre_ids] - x[post_ids])
    return D * np.bincount(post_ids, weights=currents, minlength=n_node)
