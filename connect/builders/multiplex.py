# encoding: utf-8
"""多路复用网络建立：同一批节点上，同时叠多张关系网。

三个入口，按是否在 njit 里用区分
--------------------------------
    multiplex_network   普通 Python 入口，dense 在边表和张量间切换
    multiplex_edges     @njit，返回 (layer_ids, pre_ids, post_ids, weights) 四数组
    multiplex_matrix    @njit，返回 (n_layer, n_node, n_node) 三维张量

直观画面：同一批节点在每一层是同一个实体，每层是独立的 ER 随机图，
层间没有跨层边，靠编号相同对应。节点在所有层共享一个状态。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'multiplex',
    'params': {'n_node': 30, 'n_layer': 3, 'probability': 0.1,
               'directed': False, 'dense': False},
    'returns': 'dense=False 给四数组，dense=True 给 (n_layer, n_node, n_node) 张量',
    'init': {},
    'init_note': '拓扑无状态。probability 给标量各层相同，给数组按层各取一个。',
}


# ============================================================ 普通入口

def multiplex_network(n_node, n_layer, probability=0.1, seed=None,
                      directed=False, dense=False):
    """随机建立多路复用网络，同一批节点叠 n_layer 张独立随机关系网。

    参数
    ----
    n_node : int
        节点数，编号 0 到 n_node-1，在所有层共享。
    n_layer : int
        关系网层数。
    probability : float 或 ndarray
        连接概率，给标量各层相同，给长度 n_layer 的数组时每层各取一个。
    seed : int, 可选
        随机种子。
    directed : bool
        False 无向每条边存两次，True 有向存一次。
    dense : bool
        False（默认）返回四数组，True 返回三维张量。

    返回
    ----
    dense=False 给 (layer_ids, pre_ids, post_ids, weights)，
    dense=True 给 (n_layer, n_node, n_node) 三维张量
    """
    probs = np.asarray(probability, dtype=np.float64)
    if probs.ndim == 0:
        probs = np.full(n_layer, float(probability))
    if probs.size != n_layer:
        raise ValueError('probability 给数组时长度要等于 n_layer')

    if dense:
        return multiplex_matrix(n_node, n_layer, probs, seed, directed)
    return multiplex_edges(n_node, n_layer, probs, seed, directed)


# ============================================================ njit 入口

@njit(cache=True)
def multiplex_edges(n_node, n_layer, probs, seed, directed):
    """多层随机造图，返回带层编号的边表。

    参数
    ----
    n_node : int
        节点数。
    n_layer : int
        层数。
    probs : ndarray
        长度 n_layer 的各层连接概率，标量概率先在普通入口转成数组。
    seed : int
        随机种子。
    directed : bool
        False 无向每条边存两次，True 有向存一次。

    返回
    ----
    (layer_ids, pre_ids, post_ids, weights)，layer_ids 是 int64，weights 是 float64

    说明
    ----
    容量按各层概率之和估期望行数，再留一倍半余量，不够就翻倍重跑。
    每次重跑都用同一个 seed，随机序列逐位相同，只是缓冲区更大，
    所以结果和一次性按最坏容量分配完全一致，边集不会因容量变化而不同。
    有向与无向的期望行数同式：无向的配对数是 n_node*(n_node-1)/2，
    每条边存两行，正好抵消有向的配对数。
    最坏容量 n_layer*n_node*(n_node-1) 只在概率接近 1 时才用得上，
    小概率时按它开会白占几个数量级的内存。
    """
    worst = n_layer * n_node * (n_node - 1)
    expected = probs.sum() * n_node * (n_node - 1)
    cap = min(int(expected * 1.5) + 64, worst + 1)

    while True:
        layer, pre_ids, post_ids, weights = _multiplex_core(
            n_node, n_layer, probs, seed, directed, cap)
        # 填满 cap 说明可能还有边没放下，翻倍重跑
        if layer.size < cap:
            return layer, pre_ids, post_ids, weights
        cap *= 2


@njit(cache=True)
def multiplex_matrix(n_node, n_layer, probs, seed, directed):
    """多层随机造图，返回三维张量，同点对权重叠加。

    参数
    ----
    n_node : int
        节点数。
    n_layer : int
        层数。
    probs : ndarray
        长度 n_layer 的各层连接概率。
    seed : int
        随机种子。
    directed : bool
        False 无向，True 有向。

    返回
    ----
    (n_layer, n_node, n_node) 的 float64 张量，A[l, i, j] 是第 l 层 i 到 j 的权重
    """
    layer, pre_ids, post_ids, weights = multiplex_edges(
        n_node, n_layer, probs, seed, directed)
    A = np.zeros((n_layer, n_node, n_node), dtype=np.float64)
    for e in range(layer.size):
        A[layer[e], pre_ids[e], post_ids[e]] += weights[e]
    return A


# ============================================================
# 内部核心
# ============================================================

@njit(cache=True)
def _multiplex_core(n_node, n_layer, probs, seed, directed, cap):
    """造图主循环，容量 cap 由调用方给定，写满就提前返回，交给外层翻倍重跑。"""
    if seed is not None:
        np.random.seed(seed)

    layer = np.empty(cap, dtype=np.int64)
    pre_ids = np.empty(cap, dtype=np.int64)
    post_ids = np.empty(cap, dtype=np.int64)
    weights = np.empty(cap, dtype=np.float64)

    idx = 0
    for l in range(n_layer):
        p = probs[l]
        for i in range(n_node):
            start = 0 if directed else i + 1
            for j in range(start, n_node):
                if i == j:
                    continue
                if np.random.rand() < p:
                    if idx >= cap:
                        return (layer[:idx], pre_ids[:idx], post_ids[:idx], weights[:idx])
                    layer[idx], pre_ids[idx], post_ids[idx], weights[idx] = l, i, j, 1.0
                    idx += 1
                    if not directed:
                        if idx >= cap:
                            return (layer[:idx], pre_ids[:idx], post_ids[:idx], weights[:idx])
                        layer[idx], pre_ids[idx], post_ids[idx], weights[idx] = l, j, i, 1.0
                        idx += 1
    return layer[:idx], pre_ids[:idx], post_ids[:idx], weights[:idx]
