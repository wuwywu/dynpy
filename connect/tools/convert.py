# encoding: utf-8
"""网络转换：边表与矩阵互转、networkx 和 xgi 原生对象与框架数组互转，以及边表核对。

这是拿到网络之后的转换动作，放 tools，不放在 builders，也不放在 datasets。
datasets 只负责读取，读到的 nx 或 xgi 对象要接进框架，用这里的转换函数。

分三区
------
numba 区：边表 (pre_ids, post_ids, weights) 与稠密矩阵互转，to_dense、to_edge_list、summary，
          核心全 @njit，可以在别的 njit 里直接用。
networkx 区：nx 图与框架边表互转，from_networkx、to_networkx，吃 nx 原生对象或边表。
xgi 区：边数组转 xgi 对象，to_xgi，可选单纯复形或超图，吃边数组。

约定：边表的每一行是一条边，矩阵 A[i, j] 表示 i -> j 的权重。
无向图在边表里每条边存两次，转成矩阵后是对称的；有向图只存一次。
summary 返回字典，njit 不能返回字典，所以它是一层很薄的 Python 包装，
内部只调 @njit 的 _summary_core。
"""

import numpy as np
from numba import njit
import xgi

INFO = {
    'name': 'convert',
    'params': {},
    'returns': 'to_dense 给矩阵，to_edge_list 给边表',
    'init': {},
    'init_note': '无状态。矩阵按节点数平方开，节点多时不要转，直接用边表。',
}


# ============================================================ 用户接口

@njit(cache=True)
def to_dense(pre_ids, post_ids, weights, n_node, directed=False):
    """边表转稠密矩阵。

    参数
    ----
    pre_ids, post_ids : ndarray
        边表，int64。
    weights : ndarray
        权重，float64。
    n_node : int
        节点数。
    directed : bool
        False 时若两个方向权重不一致就相加后写回两边，让矩阵对称。

    返回
    ----
    (n_node, n_node) 的 float64 矩阵。

    说明
    ----
    同一对节点有多条边时权重叠加，不是覆盖。
    """
    A = np.zeros((n_node, n_node))
    for i in range(pre_ids.size):
        A[pre_ids[i], post_ids[i]] += weights[i]

    if not directed:
        for i in range(n_node):
            for j in range(i + 1, n_node):
                if A[i, j] != A[j, i]:
                    s = A[i, j] + A[j, i]
                    A[i, j] = s
                    A[j, i] = s
    return A


@njit(cache=True)
def to_edge_list(A, tol=0.0):
    """稠密矩阵转边表。

    参数
    ----
    A : ndarray
        形状 (n_node, n_node)，绝对值大于 tol 的位置算一条边。
    tol : float
        判定阈值，0 表示不为零就算。

    返回
    ----
    (pre_ids, post_ids, weights)
    """
    n_node = A.shape[0]
    pre_ids = np.empty(A.size, np.int64)
    post_ids = np.empty(A.size, np.int64)
    weights = np.empty(A.size)
    k = 0
    for i in range(n_node):
        for j in range(A.shape[1]):
            if abs(A[i, j]) > tol:
                pre_ids[k], post_ids[k], weights[k] = i, j, A[i, j]
                k += 1
    return pre_ids[:k], post_ids[:k], weights[:k]


def summary(pre_ids, post_ids, n_node=None):
    """边表的快速核对。

    参数
    ----
    pre_ids, post_ids : ndarray
        边表。
    n_node : int, 可选
        节点数，不给就按最大编号加一推。

    返回
    ----
    dict
        n_node 节点数，n_edges 行数，n_self_loops 自环数，
        symmetric 两个方向是否都在（无向图应为 True）。

    说明
    ----
    二分随机连接的两组节点编号各自从 0 开始，pre_ids 与 post_ids 的编号会撞上，
    这时 n_self_loops 没有实际意义，看它是多少都不影响拓扑本身。
    """
    pre_ids = np.asarray(pre_ids, dtype=np.int64)
    post_ids = np.asarray(post_ids, dtype=np.int64)
    if n_node is None:
        n_node = int(max(pre_ids.max(initial=-1), post_ids.max(initial=-1))) + 1

    n_loop, symmetric = _summary_core(pre_ids, post_ids, n_node)
    return {
        'n_node': int(n_node),
        'n_edges': int(pre_ids.size),
        'n_self_loops': int(n_loop),
        'symmetric': bool(symmetric),
    }


# ------------------------------------------------ networkx 原生对象与框架边表互转

def from_networkx(G, weight_attr=None, self_loops=True):
    """networkx 图转框架边表，需要接耦合时用这个。

    节点按 G.nodes 顺序从 0 编号，names 保存原标签。
    无向图每条边补成两行，所以边表行数是边数的两倍。
    """
    nodes = list(G.nodes)
    index = {v: i for i, v in enumerate(nodes)}

    pre_ids, post_ids, weights = [], [], []
    for u, v, data in G.edges(data=True):
        if not self_loops and u == v:
            continue
        pre_ids.append(index[u])
        post_ids.append(index[v])
        weights.append(1.0 if weight_attr is None
                       else float(data.get(weight_attr, 1.0)))

    pre_ids = np.asarray(pre_ids, dtype=np.int64)
    post_ids = np.asarray(post_ids, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    names = list(nodes)

    if not G.is_directed():
        pre_ids, post_ids, weights = np.r_[pre_ids, post_ids], np.r_[post_ids, pre_ids], np.r_[weights, weights]
        order = np.lexsort((post_ids, pre_ids))
        pre_ids, post_ids, weights = pre_ids[order], post_ids[order], weights[order]

    return pre_ids, post_ids, weights, names


def to_networkx(pre_ids, post_ids, weights, n_node, directed=False, names=None):
    """框架边表转回 networkx 图。

    无向图的边表里每条边有两行，建 Graph 时重复的那行会被自动合并。
    """
    import networkx as nx
    G = nx.DiGraph() if directed else nx.Graph()
    for i in range(n_node):
        G.add_node(i)

    for i in range(pre_ids.size):
        u, v = int(pre_ids[i]), int(post_ids[i])
        if G.has_edge(u, v):
            G[u][v]['weight'] = G[u][v].get('weight', 0.0) + float(weights[i])
        else:
            G.add_edge(u, v, weight=float(weights[i]))

    if names is not None:
        G = nx.relabel_nodes(G, {i: names[i] for i in range(n_node)})
    return G


# ------------------------------------------------ 边数组转 xgi 对象

def to_xgi(edges, simplicial=True, weights=None):
    """高阶相互作用第二步：边数组转 xgi 对象，返回 SimplicialComplex 或 Hypergraph。

    参数
    ----
    edges : ndarray 或 dict
        单阶边数组 (n_edges, k)，每行一条边；
        或 higher_edges 给的 {order: 数组} 全阶字典，各阶一起喂。
    simplicial : bool
        True（默认）建 xgi.SimplicialComplex，xgi 自动补低阶面让复形闭合；
        False 建 xgi.Hypergraph，不要求闭合，给什么边就是什么。
    weights : ndarray 或 dict，可选
        每条边的权重，不给就是无权。单阶边喂长度 n_edges 的数组（或标量）；
        全阶字典喂 {order: 权重数组}，某一阶不给就那一阶无权。

    说明
    ----
    复形和超图在这里分开，权重都存在 xgi 的 weight 属性上。
    复形自动补出来的低阶边没有显式权重，只有你给的边带权重。
    第三步按阶取 ID，用 higher_order.py 的 order_edge_ids。
    """
    if isinstance(edges, dict):
        order_arrays = {o: np.asarray(a) for o, a in edges.items()}
    else:
        arr = np.asarray(edges)
        order_arrays = {arr.shape[1] - 1: arr}

    weight_arrays = _xgi_weights(weights, order_arrays)

    if weight_arrays is None:
        rows = []
        for arr in order_arrays.values():
            for row in arr:
                rows.append(list(row))
        if simplicial:
            return xgi.SimplicialComplex(rows)
        return xgi.Hypergraph(rows)

    if simplicial:
        H = xgi.SimplicialComplex()
        for o in sorted(order_arrays):
            arr = order_arrays[o]
            if o in weight_arrays:
                ebunch = [tuple(list(arr[m]) + [float(weight_arrays[o][m])])
                          for m in range(arr.shape[0])]
                H.add_weighted_simplices_from(ebunch)
            else:
                H.add_simplices_from([list(row) for row in arr])
        return H

    H = xgi.Hypergraph()
    for o in sorted(order_arrays):
        arr = order_arrays[o]
        if o in weight_arrays:
            ebunch = [tuple(list(arr[m]) + [float(weight_arrays[o][m])])
                      for m in range(arr.shape[0])]
            H.add_weighted_edges_from(ebunch)
        else:
            H.add_edges_from([list(row) for row in arr])
    return H


# ============================================================ 内部私有函数
def _xgi_weights(weights, order_arrays):
    """把 weights 规整成 {order: 一维 float64 数组}，输入 None 返回 None，并校验长度。"""
    if weights is None:
        return None

    if isinstance(weights, dict):
        weight_arrays = {o: np.asarray(w, dtype=np.float64).ravel()
                         for o, w in weights.items()}
    else:
        only_order = next(iter(order_arrays))
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim == 0:
            w = np.full(order_arrays[only_order].shape[0], float(weights))
        weight_arrays = {only_order: w.ravel()}

    for o, w in weight_arrays.items():
        if o not in order_arrays:
            raise KeyError('权重给了 %d 阶，但边里没有这一阶，可用阶：%s'
                           % (o, sorted(order_arrays)))
        if w.size != order_arrays[o].shape[0]:
            raise ValueError('%d 阶权重数 %d 和边数 %d 对不上'
                             % (o, w.size, order_arrays[o].shape[0]))
    return weight_arrays



@njit(cache=True)
def _summary_core(pre_ids, post_ids, n_node):
    """返回 (自环数, 是否对称)，供 summary 组装字典。"""
    n_loop = 0
    for i in range(pre_ids.size):
        if pre_ids[i] == post_ids[i]:
            n_loop += 1

    # 两个方向都在才算对称，用位图判，避免再排一次序
    bits = np.zeros(n_node * n_node, np.uint8)
    for i in range(pre_ids.size):
        bits[pre_ids[i] * n_node + post_ids[i]] = 1
    for i in range(pre_ids.size):
        if bits[post_ids[i] * n_node + pre_ids[i]] == 0:
            return n_loop, False
    return n_loop, True
