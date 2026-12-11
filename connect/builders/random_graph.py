# encoding: utf-8
"""随机图：给定连接概率或给定边数。

三个入口，按是否在 njit 里用区分
--------------------------------
    random_graph            普通 Python 入口，dense 在边表和矩阵间切换，交互用
    random_graph_edges      @njit，返回边表 (pre_ids, post_ids, weights)
    random_graph_matrix     @njit，返回 (n_node, n_node) 矩阵
有向版本 directed_random_graph、directed_random_graph_edges、directed_random_graph_matrix。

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
    'name': 'random_graph',
    'params': {'n_node': 100, 'probability': 0.1, 'n_edges': 0,
               'seed': None, 'dense': False},
    'returns': 'dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_node, n_node) 矩阵',
    'init': {},
    'init_note': '拓扑无状态。probability 与 n_edges 只给一个，后者按 n_node*n_node 位图判重。',
}


# ============================================================ 普通入口

def random_graph(n_node, probability=None, n_edges=None, seed=None,
                 weight=1.0, dense=False):
    """无向随机图，候选边只取上三角，每条边在结果里存两次。

    参数
    ----
    n_node : int
        节点数。
    probability : float, 可选
        每条候选边存在的概率，候选边数是 n_node(n_node-1)/2。
    n_edges : int, 可选
        固定边数，上限 n_node(n_node-1)/2，与 probability 只给一个。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。
    dense : bool
        False（默认）返回边表，True 返回矩阵。

    返回
    ----
    dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_node, n_node) 矩阵
    """
    if dense:
        return random_graph_matrix(n_node, probability, n_edges, seed, weight)
    return random_graph_edges(n_node, probability, n_edges, seed, weight)


def directed_random_graph(n_node, probability=None, n_edges=None, seed=None,
                          weight=1.0, dense=False):
    """有向随机图，候选边覆盖全部 n_node(n_node-1) 个有序对，每条边只存一次。

    参数
    ----
    n_node : int
        节点数。
    probability : float, 可选
        每条候选有序边存在的概率，候选边数是 n_node(n_node-1)。
    n_edges : int, 可选
        固定边数，上限 n_node(n_node-1)，与 probability 只给一个。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。
    dense : bool
        False（默认）返回边表，True 返回矩阵。

    返回
    ----
    dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_node, n_node) 矩阵
    """
    if dense:
        return directed_random_graph_matrix(n_node, probability, n_edges, seed, weight)
    return directed_random_graph_edges(n_node, probability, n_edges, seed, weight)


# ============================================================ njit 入口

@njit(cache=True)
def random_graph_edges(n_node, probability=None, n_edges=None, seed=None,
                       weight=1.0):
    """无向随机图边表。

    参数
    ----
    n_node : int
        节点数。
    probability : float, 可选
        每条候选边存在的概率，与 n_edges 只给一个。
    n_edges : int, 可选
        固定边数，与 probability 只给一个。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)，pre_ids、post_ids 是 int64，weights 是 float64
    """
    p = -1.0 if probability is None else probability
    m = -1 if n_edges is None else n_edges
    if p < 0.0 and m < 0:
        raise ValueError('probability 与 n_edges 要给一个')
    if p >= 0.0 and m >= 0:
        raise ValueError('probability 与 n_edges 只能给一个')
    return _build_random(n_node, p, m, False, seed, weight)


@njit(cache=True)
def random_graph_matrix(n_node, probability=None, n_edges=None, seed=None,
                        weight=1.0):
    """无向随机图矩阵。

    参数
    ----
    n_node : int
        节点数。
    probability : float, 可选
        每条候选边存在的概率，与 n_edges 只给一个。
    n_edges : int, 可选
        固定边数，与 probability 只给一个。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (n_node, n_node) 的 float64 对称矩阵
    """
    pre_ids, post_ids, weights = random_graph_edges(
        n_node, probability, n_edges, seed, weight)
    return to_dense(pre_ids, post_ids, weights, n_node, False)


@njit(cache=True)
def directed_random_graph_edges(n_node, probability=None, n_edges=None,
                                seed=None, weight=1.0):
    """有向随机图边表。

    参数
    ----
    n_node : int
        节点数。
    probability : float, 可选
        每条候选有序边存在的概率，与 n_edges 只给一个。
    n_edges : int, 可选
        固定边数，与 probability 只给一个。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)，方向由 pre_ids 指向 post_ids
    """
    p = -1.0 if probability is None else probability
    m = -1 if n_edges is None else n_edges
    if p < 0.0 and m < 0:
        raise ValueError('probability 与 n_edges 要给一个')
    if p >= 0.0 and m >= 0:
        raise ValueError('probability 与 n_edges 只能给一个')
    return _build_random(n_node, p, m, True, seed, weight)


@njit(cache=True)
def directed_random_graph_matrix(n_node, probability=None, n_edges=None,
                                 seed=None, weight=1.0):
    """有向随机图矩阵。

    参数
    ----
    n_node : int
        节点数。
    probability : float, 可选
        每条候选有序边存在的概率，与 n_edges 只给一个。
    n_edges : int, 可选
        固定边数，与 probability 只给一个。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (n_node, n_node) 的 float64 矩阵，不要求对称
    """
    pre_ids, post_ids, weights = directed_random_graph_edges(
        n_node, probability, n_edges, seed, weight)
    return to_dense(pre_ids, post_ids, weights, n_node, True)


# ============================================================
# 内部核心
# ============================================================

@njit(cache=True)
def _build_random(n_node, p, m, directed, seed, weight):
    """容量估计加加倍重跑，最后补反向边并排序。"""
    total = n_node * (n_node - 1) if directed else n_node * (n_node - 1) // 2

    if m > 0:
        if m > total:
            raise ValueError('n_edges 超过上限')
        cap = m
    else:
        if p < 0 or p > 1:
            raise ValueError('probability 要在 0 到 1 之间')
        cap = int(p * total * 1.5) + 64

    while True:
        pre_ids, post_ids = _random_core(n_node, p, m, directed, seed, cap)
        if pre_ids.size < cap:
            break
        cap *= 2

    if directed:
        weights = np.full(pre_ids.size, weight)
        return pre_ids, post_ids, weights

    # 无向图补反向边，再按 (pre_ids, post_ids) 排序，输出顺序稳定
    n_e = pre_ids.size
    all_pre_ids = np.empty(2 * n_e, np.int64)
    all_post_ids = np.empty(2 * n_e, np.int64)
    all_pre_ids[:n_e] = pre_ids
    all_post_ids[:n_e] = post_ids
    all_pre_ids[n_e:] = post_ids
    all_post_ids[n_e:] = pre_ids
    order = np.argsort(all_pre_ids * n_node + all_post_ids)
    all_pre_ids = all_pre_ids[order]
    all_post_ids = all_post_ids[order]
    return all_pre_ids, all_post_ids, np.full(all_pre_ids.size, weight)


@njit(cache=True)
def _random_core(n_node, p, m, directed, seed, cap):
    """建图主循环。

    m > 0 时按固定边数抽样，用 n_node*n_node 位图判重；否则按概率扫候选对。
    """
    if seed is not None:
        np.random.seed(seed)

    pre_ids = np.empty(cap, np.int64)
    post_ids = np.empty(cap, np.int64)

    if m > 0:
        seen = np.zeros(n_node * n_node, np.uint8)
        k = 0
        while k < m:
            a = np.random.randint(0, n_node)
            b = np.random.randint(0, n_node)
            if a == b:
                continue
            if not directed and a > b:
                a, b = b, a
            code = a * n_node + b
            if seen[code]:
                continue
            seen[code] = 1
            pre_ids[k], post_ids[k] = a, b
            k += 1
        return pre_ids[:k], post_ids[:k]

    k = 0
    if directed:
        for i in range(n_node):
            for j in range(n_node):
                if i == j:
                    continue
                if np.random.rand() < p:
                    pre_ids[k], post_ids[k] = i, j
                    k += 1
    else:
        for i in range(n_node):
            for j in range(i + 1, n_node):
                if np.random.rand() < p:
                    pre_ids[k], post_ids[k] = i, j
                    k += 1
    return pre_ids[:k], post_ids[:k]
