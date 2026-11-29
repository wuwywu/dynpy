# encoding: utf-8
"""高阶相互作用第三步：把建好的高阶边导出成稀疏 ID 或高阶邻接张量。

完整主线是三步，这里是最后一步
------------------------------
    第一步建立：builders/higher_edges.py 的 higher_edges
    第二步转对象：tools/convert.py 的 to_xgi
    第三步导出：本文件，吃边数组、全阶字典或 xgi 对象，按阶导出

普通入口（处理 xgi、dict、数组多种输入）
--------------------------------------
    order_edge_ids(data, order)
        出稀疏 (pre_ids, post_ids)，接耦合用
    edges_tensor(n_node, edges)
        出高阶邻接张量 (n_node,)*(order+1)

固定吃数组的 njit 入口，要在 njit 并行循环里用就调这两个
--------------------------------------------------------
    order_edge_ids_from_edges(edges, order)
        出 (pre_ids, post_ids)，pre_ids 形状 (n_edges*(order+1)!, order)
    edges_tensor_flat(n_node, edges)
        出长度 n_node**(order+1) 的一维张量，多维 reshape 在 Python 层做

全排列口径：一条 order 阶边含 order+1 个节点，枚举全部 (order+1)! 个排列，
一阶 2 个方向、二阶 6 个、三阶 24 个。
"""

import numpy as np
from numba import njit


# ============================================================ 普通入口

def order_edge_ids(data, order):
    """按阶枚举节点前 ID 和节点后 ID 的全部有向排列。

    参数
    ----
    data : ndarray 或 dict 或 xgi 对象
        单阶边数组 (n_edges, order+1)，或全阶字典，或 xgi 对象。
    order : int
        要哪一阶给几阶。

    返回
    ----
    (pre_ids, post_ids)
        pre_ids  : ndarray, (n_edges * (order+1)!, order)，几阶就几列
        post_ids : ndarray, (n_edges * (order+1)!,)，每个排列的最后一个节点
    """
    edges = _order_edges(data, order)
    return order_edge_ids_from_edges(edges, order)


def edges_tensor(n_node, edges):
    """边数组建高阶邻接张量，每条边按全排列置 1，张量阶数由边的列数决定。

    参数
    ----
    n_node : int
        节点数。
    edges : ndarray
        边数组 (n_edges, order+1)，二阶边给三维张量，三阶给四维。

    返回
    ----
    ndarray，形状 (n_node,)*(order+1)，每条边的全排列位置置 1。
    """
    edges = np.asarray(edges, dtype=np.int64)
    n = edges.shape[1]
    T_flat = edges_tensor_flat(n_node, edges)
    return T_flat.reshape((n_node,) * n)


# ============================================================ njit 入口

@njit(cache=True)
def order_edge_ids_from_edges(edges, order):
    """从边数组按阶出有向排列的稀疏 ID，固定吃数组。

    参数
    ----
    edges : ndarray
        单阶边数组 (n_edges, order+1)，每行一条边，节点按升序排。
    order : int
        阶数，等于边的列数减一。

    返回
    ----
    (pre_ids, post_ids)
        pre_ids  : ndarray, int64，(n_edges*(order+1)!, order)，每个排列的前 order 个节点
        post_ids : ndarray, int64，(n_edges*(order+1)!,)，每个排列的最后一个节点
    """
    if edges.shape[0] == 0:
        return (np.empty((0, order), dtype=np.int64),
                np.empty(0, dtype=np.int64))
    perm = _edge_permutations(edges)
    return (np.ascontiguousarray(perm[:, :order]),
            np.ascontiguousarray(perm[:, order]))


@njit(cache=True)
def edges_tensor_flat(n_node, edges):
    """边数组按全排列建一维高阶邻接张量，固定吃数组。

    参数
    ----
    n_node : int
        节点数。
    edges : ndarray
        边数组 (n_edges, order+1)。

    返回
    ----
    ndarray，长度 n_node**(order+1) 的 float64 一维数组，
    全排列位置置 1，多维形状在 Python 层 reshape。
    """
    n = edges.shape[1]
    size = 1
    for _ in range(n):
        size *= n_node
    T_flat = np.zeros(size, dtype=np.float64)

    perm = _edge_permutations(edges)
    for r in range(perm.shape[0]):
        linear = 0
        for c in range(n):
            linear = linear * n_node + perm[r, c]
        T_flat[linear] = 1.0
    return T_flat


# ============================================================
# 内部核心
# ============================================================

@njit(cache=True)
def _edge_permutations(edges):
    """每条边枚举全部节点排列，返回 (n_edges * n!, n)，用阶乘进制取第 p 个排列。"""
    n_edges = edges.shape[0]
    n = edges.shape[1]

    # 阶乘表一次算好，长度 length 的排列取 facts[length-1] 作基数，
    # 不必在每个排列的每一步重算 (length-1)!
    facts = np.empty(n + 1, dtype=np.int64)
    facts[0] = 1
    for k in range(1, n + 1):
        facts[k] = facts[k - 1] * k
    nfact = facts[n]

    perm = np.empty((n_edges * nfact, n), dtype=np.int64)
    row = 0
    for e in range(n_edges):
        for p in range(nfact):
            work = edges[e].copy()
            q = p
            length = n
            pos = 0
            while length > 0:
                fact = facts[length - 1]
                idx = q // fact
                q = q % fact
                perm[row, pos] = work[idx]
                for k in range(idx, length - 1):
                    work[k] = work[k + 1]
                length -= 1
                pos += 1
            row += 1
    return perm


def _order_edges(data, order):
    """从边数组或 XGI 取出指定阶的边，返回 (n_edges, order+1) int64。"""
    import xgi
    if isinstance(data, (xgi.Hypergraph, xgi.SimplicialComplex)):
        return _edges_from_xgi(data, order)

    if isinstance(data, dict):
        if order not in data:
            raise KeyError('输入里没有 %d 阶，可用阶：%s'
                           % (order, sorted(data)))
        return np.asarray(data[order], dtype=np.int64)

    arr = np.asarray(data, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != order + 1:
        raise ValueError('%d 阶边数组每行应含 %d 个节点，拿到形状 %s'
                         % (order, order + 1, arr.shape))
    return arr


def _edges_from_xgi(H, order):
    """xgi 对象按阶取边，节点映射成 0 开始的整数，返回 (n_edges, order+1)。"""
    node_index = {v: i for i, v in enumerate(H.nodes)}
    rows = []
    for e in H.edges.filterby('order', order):
        rows.append(sorted(node_index[v] for v in H.edges.members(e)))
    if not rows:
        return np.empty((0, order + 1), dtype=np.int64)
    return np.asarray(rows, dtype=np.int64)
