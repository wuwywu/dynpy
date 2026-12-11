# encoding: utf-8
"""小世界图：环上的近邻连接，加上按概率的随机重连。

三个入口，按是否在 njit 里用区分
--------------------------------
    small_world             普通 Python 入口，dense 在边表和矩阵间切换
    small_world_edges       @njit，返回边表 (pre_ids, post_ids, weights)
    small_world_matrix      @njit，返回 (n_node, n_node) 矩阵
有向版本 directed_small_world、directed_small_world_edges、directed_small_world_matrix。

重连挑新邻居用蓄水池抽样，一次遍历就够，邻接布尔矩阵判重是 O(1)。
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
    'name': 'small_world',
    'params': {'n_node': 100, 'k': 6, 'probability': 0.1, 'seed': None,
               'dense': False},
    'returns': 'dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_node, n_node) 矩阵',
    'init': {},
    'init_note': '拓扑无状态。无向版的 k 必须为偶数，有向版的 k 就是出度。',
}


# ============================================================ 普通入口

def small_world(n_node, k=6, probability=0.1, seed=None, weight=1.0, dense=False):
    """无向小世界图。

    参数
    ----
    n_node : int
        节点数。
    k : int
        每个节点在环上的近邻数，必须为偶数，前后各 k//2 个。
    probability : float
        每条边被重连的概率，0 保持规则环，1 接近随机图。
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
        return small_world_matrix(n_node, k, probability, seed, weight)
    return small_world_edges(n_node, k, probability, seed, weight)


def directed_small_world(n_node, k=3, probability=0.1, seed=None,
                         weight=1.0, dense=False):
    """有向小世界图，每个节点连环上的 k 个后继。

    参数
    ----
    n_node : int
        节点数。
    k : int
        每个节点的出度，不需要偶数。
    probability : float
        每条出边被重连的概率，0 保持规则环，1 接近随机图。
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
        return directed_small_world_matrix(n_node, k, probability, seed, weight)
    return directed_small_world_edges(n_node, k, probability, seed, weight)


# ============================================================ njit 入口

@njit(cache=True)
def small_world_edges(n_node, k=6, probability=0.1, seed=None, weight=1.0):
    """无向小世界图边表。

    参数
    ----
    n_node : int
        节点数。
    k : int
        每个节点在环上的近邻数，必须为偶数，前后各 k//2 个。
    probability : float
        每条边被重连的概率，要在 0 到 1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)，按行优先顺序，输出稳定
    """
    if probability < 0 or probability > 1:
        raise ValueError('probability 要在 0 到 1 之间')
    if k < 2 or k % 2:
        raise ValueError('无向版的 k 必须是大于等于 2 的偶数')
    if k >= n_node:
        raise ValueError('k 要小于 n_node')

    adj = np.zeros((n_node, n_node), np.bool_)
    _small_world_core(n_node, k, probability, seed, adj)
    return _from_adj(adj, n_node, weight)


@njit(cache=True)
def small_world_matrix(n_node, k=6, probability=0.1, seed=None, weight=1.0):
    """无向小世界图矩阵。

    参数
    ----
    n_node : int
        节点数。
    k : int
        每个节点在环上的近邻数，必须为偶数。
    probability : float
        每条边被重连的概率，要在 0 到 1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (n_node, n_node) 的 float64 对称矩阵
    """
    pre_ids, post_ids, weights = small_world_edges(
        n_node, k, probability, seed, weight)
    return to_dense(pre_ids, post_ids, weights, n_node, False)


@njit(cache=True)
def directed_small_world_edges(n_node, k=3, probability=0.1, seed=None,
                               weight=1.0):
    """有向小世界图边表。

    参数
    ----
    n_node : int
        节点数。
    k : int
        每个节点的出度，至少为 1。
    probability : float
        每条出边被重连的概率，要在 0 到 1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)，每个节点出度始终等于 k
    """
    if probability < 0 or probability > 1:
        raise ValueError('probability 要在 0 到 1 之间')
    if k < 1:
        raise ValueError('k 至少为 1')
    if k >= n_node:
        raise ValueError('k 要小于 n_node')

    adj = np.zeros((n_node, n_node), np.bool_)
    _directed_small_world_core(n_node, k, probability, seed, adj)
    return _from_adj(adj, n_node, weight)


@njit(cache=True)
def directed_small_world_matrix(n_node, k=3, probability=0.1, seed=None,
                                weight=1.0):
    """有向小世界图矩阵。

    参数
    ----
    n_node : int
        节点数。
    k : int
        每个节点的出度，至少为 1。
    probability : float
        每条出边被重连的概率，要在 0 到 1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (n_node, n_node) 的 float64 矩阵，不要求对称
    """
    pre_ids, post_ids, weights = directed_small_world_edges(
        n_node, k, probability, seed, weight)
    return to_dense(pre_ids, post_ids, weights, n_node, True)


# ============================================================
# 内部核心
# ============================================================

@njit(cache=True)
def _from_adj(adj, n_node, weight):
    """布尔邻接矩阵转边表，按行优先顺序，输出稳定。"""
    n_e = 0
    for i in range(n_node):
        for j in range(n_node):
            if adj[i, j]:
                n_e += 1

    pre_ids = np.empty(n_e, np.int64)
    post_ids = np.empty(n_e, np.int64)
    k = 0
    for i in range(n_node):
        for j in range(n_node):
            if adj[i, j]:
                pre_ids[k], post_ids[k] = i, j
                k += 1
    return pre_ids, post_ids, np.full(n_e, weight)


@njit(cache=True)
def _small_world_core(n_node, k, probability, seed, adj):
    """无向建图：先铺环，再按概率重连，重连时两条反向边一起挪。"""
    if seed is not None:
        np.random.seed(seed)

    half = k // 2
    for i in range(n_node):
        for d in range(1, half + 1):
            j = (i + d) % n_node
            adj[i, j] = True
            adj[j, i] = True

    for i in range(n_node):
        for d in range(1, half + 1):
            if np.random.rand() >= probability:
                continue
            old = (i + d) % n_node
            if not adj[i, old]:
                continue

            # 数一遍合法的新邻居：不是自己、也还不是邻居
            count = 0
            for x in range(n_node):
                if x != i and not adj[i, x]:
                    count += 1
            if count == 0:
                continue

            # 蓄水池抽样：等概率取第 pick 个合法点，不建临时数组
            pick = np.random.randint(0, count)
            chosen = -1
            seen = 0
            for x in range(n_node):
                if x != i and not adj[i, x]:
                    if seen == pick:
                        chosen = x
                        break
                    seen += 1

            adj[i, old] = False
            adj[old, i] = False
            adj[i, chosen] = True
            adj[chosen, i] = True


@njit(cache=True)
def _directed_small_world_core(n_node, k, probability, seed, adj):
    """有向建图：每个点连后继 k 个，重连只动出边。"""
    if seed is not None:
        np.random.seed(seed)

    for i in range(n_node):
        for d in range(1, k + 1):
            adj[i, (i + d) % n_node] = True

    for i in range(n_node):
        for d in range(1, k + 1):
            if np.random.rand() >= probability:
                continue
            old = (i + d) % n_node
            if not adj[i, old]:
                continue

            count = 0
            for x in range(n_node):
                if x != i and not adj[i, x]:
                    count += 1
            if count == 0:
                continue

            pick = np.random.randint(0, count)
            chosen = -1
            seen = 0
            for x in range(n_node):
                if x != i and not adj[i, x]:
                    if seen == pick:
                        chosen = x
                        break
                    seen += 1

            adj[i, old] = False
            adj[i, chosen] = True
