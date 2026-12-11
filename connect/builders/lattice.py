# encoding: utf-8
"""规则拓扑：环、二维网格、二分随机连接。

每个造图函数三个入口，按是否在 njit 里用区分：普通入口带 dense 切换，
_edges 是 @njit 边表，_matrix 是 @njit 矩阵。
    ring_lattice            无向环，每个点连前后各 k//2 个
    directed_ring_lattice   有向环，每个点连后继 k 个
    grid_2d                 二维网格，4 邻接或 8 邻接，无流或周期
    binary_random           两组节点之间的随机连接

规则拓扑边数上界可直接算出，不需要容量估计。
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
    'name': 'lattice',
    'params': {'n_node': 100, 'k': 4, 'dense': False},
    'returns': 'dense=False 给 (pre_ids, post_ids, weights)，dense=True 给矩阵',
    'init': {},
    'init_note': '拓扑无状态。grid_2d 里节点按行优先编号，idx = i * n_y + j。',
}


# ============================================================ 普通入口

def ring_lattice(n_node, k=2, weight=1.0, dense=False):
    """无向环，每个节点连前后各 k//2 个。

    参数
    ----
    n_node : int
        节点数。
    k : int
        度数，必须为偶数，且小于 n_node。
    weight : float
        统一的边权。
    dense : bool
        False（默认）返回边表，True 返回矩阵。

    返回
    ----
    dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_node, n_node) 矩阵
    """
    if dense:
        return ring_lattice_matrix(n_node, k, weight)
    return ring_lattice_edges(n_node, k, weight)


def directed_ring_lattice(n_node, k=2, weight=1.0, dense=False):
    """有向环，每个节点连后继 k 个。

    参数
    ----
    n_node : int
        节点数。
    k : int
        出度，至少为 1，且小于 n_node。
    weight : float
        统一的边权。
    dense : bool
        False（默认）返回边表，True 返回矩阵。

    返回
    ----
    dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_node, n_node) 矩阵
    """
    if dense:
        return directed_ring_lattice_matrix(n_node, k, weight)
    return directed_ring_lattice_edges(n_node, k, weight)


def grid_2d(n_x, n_y, periodic=False, diagonal=False, weight=1.0, dense=False):
    """二维网格，节点按行优先编号 idx = i * n_y + j。

    参数
    ----
    n_x, n_y : int
        行数与列数，节点总数 n_x*n_y。
    periodic : bool
        False 无流边界只连存在的邻居，True 周期边界越过边界绕回。
    diagonal : bool
        False 只连上下左右，True 再加四个对角。
    weight : float
        统一的边权。
    dense : bool
        False（默认）返回边表，True 返回矩阵。

    返回
    ----
    dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_x*n_y, n_x*n_y) 矩阵
    """
    if dense:
        return grid_2d_matrix(n_x, n_y, periodic, diagonal, weight)
    return grid_2d_edges(n_x, n_y, periodic, diagonal, weight)


def binary_random(n_pre, n_post, probability=0.1, seed=None, weight=1.0,
                  dense=False):
    """两组节点之间的随机连接，有向口径，每条边只存一次。

    参数
    ----
    n_pre, n_post : int
        前层与后层的节点数。
    probability : float
        连接概率，要在 0 到 1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。
    dense : bool
        False（默认）返回边表，True 返回 (n_post, n_pre) 矩阵，行是后层、列是前层。

    返回
    ----
    dense=False 给 (pre_ids, post_ids, weights)，dense=True 给 (n_post, n_pre) 矩阵
    """
    if dense:
        return binary_random_matrix(n_pre, n_post, probability, seed, weight)
    return binary_random_edges(n_pre, n_post, probability, seed, weight)


# ============================================================ njit 入口

@njit(cache=True)
def ring_lattice_edges(n_node, k=2, weight=1.0):
    """无向环边表。

    参数
    ----
    n_node : int
        节点数。
    k : int
        度数，必须为偶数且小于 n_node。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)，pre_ids、post_ids 是 int64，weights 是 float64
    """
    if k < 2 or k % 2:
        raise ValueError('无向环的 k 必须是大于等于 2 的偶数')
    if k >= n_node:
        raise ValueError('k 要小于 n_node')

    pre_ids = np.empty(n_node * k, np.int64)
    post_ids = np.empty(n_node * k, np.int64)
    _ring_core(n_node, k, pre_ids, post_ids)
    return pre_ids, post_ids, np.full(pre_ids.size, weight)


@njit(cache=True)
def ring_lattice_matrix(n_node, k=2, weight=1.0):
    """无向环矩阵。

    参数
    ----
    n_node : int
        节点数。
    k : int
        度数，必须为偶数且小于 n_node。
    weight : float
        统一的边权。

    返回
    ----
    (n_node, n_node) 的 float64 对称矩阵
    """
    pre_ids, post_ids, weights = ring_lattice_edges(n_node, k, weight)
    return to_dense(pre_ids, post_ids, weights, n_node, False)


@njit(cache=True)
def directed_ring_lattice_edges(n_node, k=2, weight=1.0):
    """有向环边表。

    参数
    ----
    n_node : int
        节点数。
    k : int
        出度，至少为 1 且小于 n_node。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)
    """
    if k < 1:
        raise ValueError('k 至少为 1')
    if k >= n_node:
        raise ValueError('k 要小于 n_node')

    pre_ids = np.empty(n_node * k, np.int64)
    post_ids = np.empty(n_node * k, np.int64)
    _directed_ring_core(n_node, k, pre_ids, post_ids)
    return pre_ids, post_ids, np.full(pre_ids.size, weight)


@njit(cache=True)
def directed_ring_lattice_matrix(n_node, k=2, weight=1.0):
    """有向环矩阵。

    参数
    ----
    n_node : int
        节点数。
    k : int
        出度，至少为 1 且小于 n_node。
    weight : float
        统一的边权。

    返回
    ----
    (n_node, n_node) 的 float64 矩阵，不要求对称
    """
    pre_ids, post_ids, weights = directed_ring_lattice_edges(n_node, k, weight)
    return to_dense(pre_ids, post_ids, weights, n_node, True)


@njit(cache=True)
def grid_2d_edges(n_x, n_y, periodic=False, diagonal=False, weight=1.0):
    """二维网格边表，每条边存两次。

    参数
    ----
    n_x, n_y : int
        行数与列数。
    periodic : bool
        True 为周期边界，False 为无流边界。
    diagonal : bool
        True 加四个对角，False 只连上下左右。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)
    """
    n_node = n_x * n_y
    per_node = 4 if diagonal else 2     # 上三角方向数，存两次后翻倍
    cap = 2 * n_node * per_node

    pre_ids = np.empty(cap, np.int64)
    post_ids = np.empty(cap, np.int64)
    k = _grid_core(n_x, n_y, periodic, diagonal, pre_ids, post_ids)
    return pre_ids[:k], post_ids[:k], np.full(k, weight)


@njit(cache=True)
def grid_2d_matrix(n_x, n_y, periodic=False, diagonal=False, weight=1.0):
    """二维网格矩阵。

    参数
    ----
    n_x, n_y : int
        行数与列数。
    periodic : bool
        True 为周期边界，False 为无流边界。
    diagonal : bool
        True 加四个对角，False 只连上下左右。
    weight : float
        统一的边权。

    返回
    ----
    (n_node, n_node) 的 float64 对称矩阵，n_node = n_x*n_y
    """
    n_node = n_x * n_y
    pre_ids, post_ids, weights = grid_2d_edges(
        n_x, n_y, periodic, diagonal, weight)
    return to_dense(pre_ids, post_ids, weights, n_node, False)


@njit(cache=True)
def binary_random_edges(n_pre, n_post, probability=0.1, seed=None, weight=1.0):
    """二分随机连接边表。

    参数
    ----
    n_pre, n_post : int
        前层与后层的节点数。
    probability : float
        连接概率，要在 0 到 1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (pre_ids, post_ids, weights)，pre_ids 取 0..n_pre-1，post_ids 取 0..n_post-1
    """
    if probability < 0 or probability > 1:
        raise ValueError('probability 要在 0 到 1 之间')

    cap = n_pre * n_post
    pre_ids = np.empty(cap, np.int64)
    post_ids = np.empty(cap, np.int64)
    k = _binary_random_core(n_pre, n_post, probability, seed, pre_ids, post_ids)
    return pre_ids[:k], post_ids[:k], np.full(k, weight)


@njit(cache=True)
def binary_random_matrix(n_pre, n_post, probability=0.1, seed=None, weight=1.0):
    """二分随机连接矩阵。

    参数
    ----
    n_pre, n_post : int
        前层与后层的节点数。
    probability : float
        连接概率，要在 0 到 1 之间。
    seed : int, 可选
        随机种子。
    weight : float
        统一的边权。

    返回
    ----
    (n_post, n_pre) 的 float64 矩阵，行是后层、列是前层
    """
    pre_ids, post_ids, weights = binary_random_edges(
        n_pre, n_post, probability, seed, weight)
    A = np.zeros((n_post, n_pre))
    for i in range(pre_ids.size):
        A[post_ids[i], pre_ids[i]] += weights[i]
    return A


# ============================================================
# 内部核心
# ============================================================

@njit(cache=True)
def _ring_core(n_node, k, pre_ids, post_ids):
    """无向环：每个点写前后各 k//2 条，正反各一行。"""
    half = k // 2
    idx = 0
    for i in range(n_node):
        for d in range(1, half + 1):
            pre_ids[idx], post_ids[idx] = i, (i + d) % n_node
            idx += 1
            pre_ids[idx], post_ids[idx] = i, (i - d) % n_node
            idx += 1


@njit(cache=True)
def _directed_ring_core(n_node, k, pre_ids, post_ids):
    """有向环：每个点只写后继 k 条。"""
    idx = 0
    for i in range(n_node):
        for d in range(1, k + 1):
            pre_ids[idx], post_ids[idx] = i, (i + d) % n_node
            idx += 1


@njit(cache=True)
def _grid_core(n_x, n_y, periodic, diagonal, pre_ids, post_ids):
    """二维网格，每个方向写正反两条，返回实际写入的边数。"""
    idx = 0
    for i in range(n_x):
        for j in range(n_y):
            for di in range(0, 2):
                for dj in (-1, 0, 1):
                    # 只取上三角方向的四个：右、左下、正下、右下
                    if di == 0 and dj != 1:
                        continue
                    if di == 1 and dj != 0 and not diagonal:
                        continue
                    ni = i + di
                    nj = j + dj
                    if periodic:
                        ni %= n_x
                        nj %= n_y
                    elif ni < 0 or ni >= n_x or nj < 0 or nj >= n_y:
                        continue
                    a = i * n_y + j
                    b = ni * n_y + nj
                    pre_ids[idx], post_ids[idx] = a, b
                    idx += 1
                    pre_ids[idx], post_ids[idx] = b, a
                    idx += 1
    return idx


@njit(cache=True)
def _binary_random_core(n_pre, n_post, probability, seed, pre_ids, post_ids):
    """两组节点之间的随机连接，返回边数。"""
    if seed is not None:
        np.random.seed(seed)

    idx = 0
    for j in range(n_post):
        for i in range(n_pre):
            if np.random.rand() < probability:
                pre_ids[idx], post_ids[idx] = i, j
                idx += 1
    return idx
