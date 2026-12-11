# encoding: utf-8
"""无标度图：初始全连接，之后每个新节点按度的比例连若干个已有节点。

三个入口，按是否在 njit 里用区分
--------------------------------
    scale_free            普通 Python 入口，dense 在边表和矩阵间切换
    scale_free_edges      @njit，返回边表 (pre_ids, post_ids, weights)
    scale_free_matrix     @njit，返回 (n_node, n_node) 矩阵

要在 njit 并行循环里造图，直接用 _edges 或 _matrix 两个固定类型的函数。
"""

import numpy as np
from numba import njit

try:
    from ..tools.convert import to_dense
except ImportError:
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))   # 本文件所在目录
    sys.path.append(os.path.dirname(here))             # 上一级目录
    from tools.convert import to_dense

INFO = {
    'name': 'scale_free',
    'params': {'n_node': 100, 'n_init': 5, 'n_add': 2, 'seed': None,
               'dense': False},
    'returns': 'dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_node, n_node) 矩阵',
    'init': {},
    'init_note': '拓扑无状态。n_add 必须小于 n_init，否则初始子图里没有足够的点可连。',
}


# ============================================================ 普通入口

def scale_free(n_node, n_init=5, n_add=2, seed=None, weight=1.0, dense=False):
    """无标度图，每条边在结果里存两次。

    参数
    ----
    n_node : int
        总节点数。
    n_init : int
        初始全连接子图的节点数，这部分边数是 n_init(n_init-1)/2。
    n_add : int
        每个新节点连出的边数，必须小于 n_init。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。
    dense : bool
        False（默认）返回边表，True 返回矩阵。

    返回
    ----
    dense=False 给 (pre_ids, post_ids, weights)，dense=True 给矩阵
    """
    if dense:
        return scale_free_matrix(n_node, n_init, n_add, seed, weight)
    return scale_free_edges(n_node, n_init, n_add, seed, weight)


# ============================================================ njit 入口

@njit(cache=True)
def scale_free_edges(n_node, n_init=5, n_add=2, seed=None, weight=1.0):
    """无标度图边表。

    参数
    ----
    n_node : int
        总节点数，要大于 n_init。
    n_init : int
        初始全连接子图的节点数，至少为 2。
    n_add : int
        每个新节点连出的边数，要在 1 到 n_init-1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)，pre_ids、post_ids 是 int64，weights 是 float64
    """
    if n_init < 2:
        raise ValueError('n_init 至少为 2')
    if n_add < 1 or n_add >= n_init:
        raise ValueError('n_add 要在 1 到 n_init-1 之间')
    if n_node <= n_init:
        raise ValueError('n_node 要大于 n_init')

    # 边数上界：初始子图全部保留，之后每个新节点贡献 n_add 条，正反各一行
    cap = n_init * (n_init - 1) + 2 * n_add * (n_node - n_init)
    pre_ids, post_ids = _scale_free_core(n_node, n_init, n_add, seed, cap)
    return pre_ids, post_ids, np.full(pre_ids.size, weight)


@njit(cache=True)
def scale_free_matrix(n_node, n_init=5, n_add=2, seed=None, weight=1.0):
    """无标度图矩阵。

    参数
    ----
    n_node : int
        总节点数，要大于 n_init。
    n_init : int
        初始全连接子图的节点数，至少为 2。
    n_add : int
        每个新节点连出的边数，要在 1 到 n_init-1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (n_node, n_node) 的 float64 对称矩阵
    """
    pre_ids, post_ids, weights = scale_free_edges(
        n_node, n_init, n_add, seed, weight)
    return to_dense(pre_ids, post_ids, weights, n_node, False)


# ============================================================
# 内部核心
# ============================================================

@njit(cache=True)
def _scale_free_core(n_node, n_init, n_add, seed, cap):
    """建图主循环：初始全连接，再逐个新节点按度抽点连接。"""
    if seed is not None:
        np.random.seed(seed)

    pre_ids = np.empty(cap, np.int64)
    post_ids = np.empty(cap, np.int64)
    deg = np.zeros(n_node, np.int64)
    cum = np.zeros(n_node)
    k = 0

    # 初始全连接子图，正反两条边都写，度各加 1
    for i in range(n_init):
        for j in range(i + 1, n_init):
            pre_ids[k], post_ids[k] = i, j
            k += 1
            pre_ids[k], post_ids[k] = j, i
            k += 1
            deg[i] += 1
            deg[j] += 1

    total = 0.0
    for i in range(n_init):
        total += deg[i]
        cum[i] = total

    for v in range(n_init, n_node):
        picked = 0
        while picked < n_add:
            r = np.random.rand() * total
            # 找第一个前缀和 >= r 的节点，前缀和与度成正比，也就是按度抽样
            t = np.searchsorted(cum[:v], r)
            # 命中本轮已经连过的节点时沿前缀和继续往后找，不重抽随机数
            while t < v:
                dup = False
                for q in range(k - 2 * picked, k):
                    if post_ids[q] == t:
                        dup = True
                        break
                if not dup:
                    break
                t += 1
            if t >= v:
                continue

            pre_ids[k], post_ids[k] = v, t
            k += 1
            pre_ids[k], post_ids[k] = t, v
            k += 1
            deg[v] += 1
            deg[t] += 1
            picked += 1

        # 新节点加入后重算前缀和，长度只到 v+1
        total = 0.0
        for i in range(v + 1):
            total += deg[i]
            cum[i] = total

    return pre_ids[:k], post_ids[:k]
