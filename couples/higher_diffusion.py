# encoding: utf-8
"""高阶扩散耦合，稀疏高阶边表存储。

模型
----
在每条 d 阶超边内，d 个前节点的平均状态与后节点之差，注入后节点：

    I_i = D * sum_{e -> i} w_e * ( mean(x_pre1 ... x_pred) - x_i )
        = D * sum_{e -> i} w_e * ( (x_pre1 + ... + x_pred) / d - x_i )

这是普通扩散在高阶上的对应，整体守恒，超边内部往平均方向拉平。
一阶（d=1）时退化成普通 diffusion，前节点只有一个，均值就是它自己。

输入口径
--------
和 higher_synergy 一样，直接吃 order_edge_ids 的全排列稀疏输出，
pre_ids (n_rows, d)、post_ids (n_rows,)、weights (n_rows,)。
固定后节点后前 d 个节点有 d! 个排列，均值都相同，所以这条超边对该
节点的扩散项重复 d! 份，要单份把 D 除以 d!。

无状态，逐行算均值差再用 bincount 聚合，O(n_rows)。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'higher_diffusion',
    'params': {'D': 0.5},
    'sparse': ['pre_ids', 'post_ids', 'weights'],
    'returns': '长度 n_node 的高阶耦合电流（只含这一个分量）',
    'init': {},
    'init_note': '无状态，不需要初值。pre_ids 是 order_edge_ids 的多列二维数组。',
}


@njit(cache=True)
def higher_diffusion_coupling(t, x, pre_ids, post_ids, weights, D=0.5):
    """高阶扩散耦合，返回每个节点收到的扩散电流。

    参数
    ----
    t : float
        当前时间，扩散不显含时间，保留以对齐节点内核的调用顺序。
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
        每个节点收到的扩散电流，直接加到导数对应分量上。
    """
    n_node = x.size
    n_rows = post_ids.size
    d = pre_ids.shape[1]

    contributions = np.empty(n_rows, dtype=np.float64)
    for e in range(n_rows):
        total = 0.0
        for p in range(d):
            total += x[pre_ids[e, p]]
        contributions[e] = D * weights[e] * (total / d - x[post_ids[e]])

    return np.bincount(post_ids, weights=contributions, minlength=n_node)
