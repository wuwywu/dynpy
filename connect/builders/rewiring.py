# encoding: utf-8
"""时变重连：按比例拆掉已有边，再补上同样数量的新边。

三个入口，按是否在 njit 里用区分
--------------------------------
    rewire            普通 Python 入口，dense 在边表和矩阵间切换
    rewire_edges      @njit，返回新边表 (pre_ids, post_ids, weights)
    rewire_matrix     @njit，返回 (n_node, n_node) 矩阵

手头是矩阵先 to_edge_list 转边表，输入本身不被修改。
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
    'name': 'rewire',
    'params': {'eta': 0.1, 'seed': None, 'dense': False},
    'returns': 'dense=False 给新边表，dense=True 给新矩阵，输入不被修改',
    'init': {},
    'init_note': '拓扑无状态。eta 是重连比例，0 原样返回，1 边全部换掉。',
}


# ============================================================ 普通入口

def rewire(pre_ids, post_ids, weights, n_node, eta=0.1, seed=None,
           weight=1.0, dense=False):
    """按比例重连边表，输入不被修改。

    参数
    ----
    pre_ids, post_ids, weights : ndarray
        原始边表，pre_ids、post_ids 是 int64，weights 是 float64。
    n_node : int
        节点数。
    eta : float
        重连比例，要在 0 到 1，实际换掉的边数是 int(边数 * eta)。
    seed : int, 可选
        随机种子。
    weight : float
        新增边的权重，保留的边沿用原权重。
    dense : bool
        False（默认）返回边表，True 返回矩阵。

    返回
    ----
    dense=False 给新的 (pre_ids, post_ids, weights)，dense=True 给 (n_node, n_node) 矩阵
    """
    if dense:
        return rewire_matrix(pre_ids, post_ids, weights, n_node,
                             eta, seed, weight)
    return rewire_edges(pre_ids, post_ids, weights, n_node, eta, seed, weight)


# ============================================================ njit 入口

@njit(cache=True)
def rewire_edges(pre_ids, post_ids, weights, n_node, eta=0.1, seed=None,
                 weight=1.0):
    """重连边表，输入不改写。

    参数
    ----
    pre_ids, post_ids, weights : ndarray
        原始边表。
    n_node : int
        节点数。
    eta : float
        重连比例，要在 0 到 1。
    seed : int, 可选
        随机种子。
    weight : float
        新增边的权重。

    返回
    ----
    新的 (pre_ids, post_ids, weights)，无向输入保持对称、边数守恒
    """
    if eta < 0 or eta > 1:
        raise ValueError('eta 要在 0 到 1 之间')

    bits = np.zeros(n_node * n_node, np.uint8)
    for i in range(pre_ids.size):
        bits[pre_ids[i] * n_node + post_ids[i]] = 1

    symmetric = True
    for i in range(pre_ids.size):
        if bits[post_ids[i] * n_node + pre_ids[i]] == 0:
            symmetric = False
            break

    if symmetric:
        return _rewire_undirected(pre_ids, post_ids, weights, n_node,
                                  eta, seed, weight)
    return _rewire_core(pre_ids, post_ids, weights, n_node,
                        eta, seed, weight)


@njit(cache=True)
def rewire_matrix(pre_ids, post_ids, weights, n_node, eta=0.1, seed=None,
                  weight=1.0):
    """重连矩阵，按结果是否对称决定有向口径。

    参数
    ----
    pre_ids, post_ids, weights : ndarray
        原始边表。
    n_node : int
        节点数。
    eta : float
        重连比例，要在 0 到 1。
    seed : int, 可选
        随机种子。
    weight : float
        新增边的权重。

    返回
    ----
    (n_node, n_node) 的 float64 矩阵，无向结果对称，有向结果不要求对称
    """
    new_pre, new_post, new_weights = rewire_edges(
        pre_ids, post_ids, weights, n_node, eta, seed, weight)

    bits = np.zeros(n_node * n_node, np.uint8)
    for i in range(new_pre.size):
        bits[new_pre[i] * n_node + new_post[i]] = 1
    symmetric = True
    for i in range(new_pre.size):
        if bits[new_post[i] * n_node + new_pre[i]] == 0:
            symmetric = False
            break
    return to_dense(new_pre, new_post, new_weights, n_node, not symmetric)


# ============================================================
# 内部核心
# ============================================================

@njit(cache=True)
def _rewire_undirected(pre_ids, post_ids, weights, n_node, eta, seed, weight):
    """无向图只重连上三角那部分，再成对展开。"""
    n_loop = 0
    n_upper = 0
    for i in range(pre_ids.size):
        if pre_ids[i] == post_ids[i]:
            n_loop += 1
        elif pre_ids[i] < post_ids[i]:
            n_upper += 1

    up_pre_ids = np.empty(n_upper, np.int64)
    up_post_ids = np.empty(n_upper, np.int64)
    up_weights = np.empty(n_upper)
    loop_pre_ids = np.empty(n_loop, np.int64)
    loop_weights = np.empty(n_loop)

    u = 0
    s = 0
    for i in range(pre_ids.size):
        if pre_ids[i] == post_ids[i]:
            loop_pre_ids[s], loop_weights[s] = pre_ids[i], weights[i]
            s += 1
        elif pre_ids[i] < post_ids[i]:
            up_pre_ids[u], up_post_ids[u], up_weights[u] = pre_ids[i], post_ids[i], weights[i]
            u += 1

    core_pre_ids, core_post_ids, core_weights = _rewire_core(
        up_pre_ids, up_post_ids, up_weights, n_node, eta, seed, weight)

    total = 2 * core_pre_ids.size + n_loop
    out_pre_ids = np.empty(total, np.int64)
    out_post_ids = np.empty(total, np.int64)
    out_weights = np.empty(total)
    k = 0
    for i in range(core_pre_ids.size):
        out_pre_ids[k], out_post_ids[k], out_weights[k] = core_pre_ids[i], core_post_ids[i], core_weights[i]
        k += 1
        out_pre_ids[k], out_post_ids[k], out_weights[k] = core_post_ids[i], core_pre_ids[i], core_weights[i]
        k += 1
    for i in range(n_loop):
        out_pre_ids[k], out_post_ids[k], out_weights[k] = loop_pre_ids[i], loop_pre_ids[i], loop_weights[i]
        k += 1

    order = np.argsort(out_pre_ids * n_node + out_post_ids)
    return out_pre_ids[order], out_post_ids[order], out_weights[order]


@njit(cache=True)
def _rewire_core(pre_ids, post_ids, weights, n_node, eta, seed, weight):
    """随机拆掉 eta 比例的边，再补同样数量的新边，返回新边表。"""
    if seed is not None:
        np.random.seed(seed)

    n_edges = pre_ids.size
    if n_edges == 0:
        return pre_ids, post_ids, weights

    n_del = int(n_edges * eta)

    keep = np.ones(n_edges, np.uint8)
    for _ in range(n_del):
        while True:
            idx = np.random.randint(0, n_edges)
            if keep[idx]:
                keep[idx] = 0
                break

    # 保留的边全部登记进位图，补边时直接查，避免生成重复边
    seen = np.zeros(n_node * n_node, np.uint8)
    n_keep = 0
    for i in range(n_edges):
        if keep[i]:
            seen[pre_ids[i] * n_node + post_ids[i]] = 1
            n_keep += 1

    new_pre_ids = np.empty(n_keep + n_del, np.int64)
    new_post_ids = np.empty(n_keep + n_del, np.int64)
    new_weights = np.empty(n_keep + n_del)

    k = 0
    for i in range(n_edges):
        if keep[i]:
            new_pre_ids[k], new_post_ids[k], new_weights[k] = pre_ids[i], post_ids[i], weights[i]
            k += 1

    added = 0
    while added < n_del:
        a = np.random.randint(0, n_node)
        b = np.random.randint(0, n_node)
        if a == b:
            continue
        code = a * n_node + b
        if seen[code]:
            continue
        seen[code] = 1
        new_pre_ids[k], new_post_ids[k], new_weights[k] = a, b, weight
        k += 1
        added += 1

    return new_pre_ids[:k], new_post_ids[:k], new_weights[:k]
