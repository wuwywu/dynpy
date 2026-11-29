# encoding: utf-8
"""高阶协同乘积耦合，稀疏高阶边表存储。

模型
----
高阶相互作用最标志性的形式：一条 d 阶超边里，d 个前节点的状态乘积，
协同作用于后节点，这一项不能拆成两两之和：

    I_i = D * sum_{e -> i} w_e * x_{pre1} x_{pre2} ... x_{pred}

D 是整体耦合强度，weights 是单条超边的权重。

输入口径
--------
直接吃 tools/higher_order.py 的 order_edge_ids 给的全排列稀疏输出：

    pre_ids  : (n_rows, d)，d 个前节点，几阶就几列
    post_ids : (n_rows,)，后节点
    weights  : (n_rows,)，每条排列的权重

一条 d 阶超边枚举 (d+1)! 个排列，每个成员轮流当一次后节点，所以对某个
节点，这条超边贡献 d! 份相同的乘积（前 d 个节点的排列乘积都一样）。
要单份就把 D 除以 d!，这里保持全排列原样累加，不藏隐式归一。

无状态，不构造高阶稠密张量，逐行算乘积再用 bincount 聚合，O(n_rows)。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'higher_synergy',
    'params': {'D': 0.5},
    'sparse': ['pre_ids', 'post_ids', 'weights'],
    'returns': '长度 n_node 的高阶耦合电流（只含这一个分量）',
    'init': {},
    'init_note': '无状态，不需要初值。pre_ids 是 order_edge_ids 的多列二维数组。',
}


@njit(cache=True)
def higher_synergy_coupling(t, x, pre_ids, post_ids, weights, D=0.5):
    """高阶协同乘积耦合，返回每个节点收到的协同电流。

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
        for p in range(d):
            prod *= x[pre_ids[e, p]]
        contributions[e] = D * weights[e] * prod

    return np.bincount(post_ids, weights=contributions, minlength=n_node)
