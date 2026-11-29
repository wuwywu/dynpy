# encoding: utf-8
"""高阶协同偏差耦合，稀疏高阶边表存储。

模型
----
一条 d 阶超边里，d 个前节点相对后节点的偏差，各自相乘后协同作用：

    I_i = D * sum_{e -> i} w_e * (x_pre1 - x_i)(x_pre2 - x_i) ... (x_pred - x_i)

这是单纯复形上协同耦合的经典形式。和直接乘积的区别：这里先减后节点再乘，
所以节点状态一致时所有偏差为零，协同项自动消失，只在有差异时起作用。
二阶三角形上就是 (x_j - x_i)(x_k - x_i)，常用于高阶同步、爆炸性转变。

输入口径
--------
同样吃 order_edge_ids 的全排列稀疏输出，pre_ids (n_rows, d)、
post_ids (n_rows,)、weights (n_rows,)。固定后节点有 d! 个排列，
偏差乘积相同，所以这条超边对该节点重复 d! 份，要单份把 D 除以 d!。

无状态，逐行算偏差乘积再用 bincount 聚合，O(n_rows)。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'higher_simplicial',
    'params': {'D': 0.5},
    'sparse': ['pre_ids', 'post_ids', 'weights'],
    'returns': '长度 n_node 的高阶耦合电流（只含这一个分量）',
    'init': {},
    'init_note': '无状态，不需要初值。pre_ids 是 order_edge_ids 的多列二维数组。',
}


@njit(cache=True)
def higher_simplicial_coupling(t, x, pre_ids, post_ids, weights, D=0.5):
    """高阶协同偏差耦合，返回每个节点收到的协同电流。

    参数
    ----
    t : float
        当前时间，协同项不显含时间，保留以对齐节点内核的调用顺序。
    x : ndarray, shape (n_node,)
        参与耦合的状态分量，调用方先自己取，例如 y[:n_node]。
    pre_ids : ndarray of int, shape (n_rows, d)
        order_edge_ids 给的前节点，几阶就几列。
    post_ids : ndarray of int, shape (n_rows,)
        每行的后节点。
    weights : ndarray, shape (n_rows,)
        每条排列的权重。
    D : float, 默认 0.5
        整体耦合强度，和单边权重相乘，二者只调一个给绝对量。

    返回
    ----
    ndarray, shape (n_node,)
        每个节点收到的协同电流，直接加到导数对应分量上。
    """
    n_node = x.size
    n_rows = post_ids.size
    d = pre_ids.shape[1]

    contributions = np.empty(n_rows, dtype=np.float64)
    for e in range(n_rows):
        prod = 1.0
        post = post_ids[e]
        for p in range(d):
            prod *= x[pre_ids[e, p]] - x[post]
        contributions[e] = D * weights[e] * prod

    return np.bincount(post_ids, weights=contributions, minlength=n_node)
