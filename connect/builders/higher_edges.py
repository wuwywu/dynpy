# encoding: utf-8
"""高阶相互作用第一步：给邻接矩阵或某一阶边，逐阶建立更高阶的边。

完整主线是三步，这里是第一步
----------------------------
    第一步建立：本文件，给边数组或全阶字典
    第二步转对象：tools/convert.py 的 to_xgi，给 xgi 复形或超图
    第三步导出：tools/higher_order.py 的 order_edge_ids、edges_tensor

这里只负责建立，不做转换
------------------------
    两个入口，输入都自动识别：
    next_order_edges(data)                 单步建立下一阶，@njit(cache=True)
    higher_edges(data, order, max_order)   逐阶枚举，阶数自己控制，普通 Python

阶数口径
--------
    一条边含几个节点决定它是几阶：
    一阶边含 2 个节点，就是普通边
    二阶边含 3 个节点
    k 阶边含 k+1 个节点
    每一阶用一个 (n_edges, k+1) 数组表示，每行一条边，节点按升序排。

两种输入都接，内部自己认
------------------------
    邻接矩阵：方阵，里面存边权，无权图就是 0 和 1
    边数组：(n_edges, k+1)，列数是阶数加一
    喂邻接矩阵进来，内部先取上三角非零位置降成一阶边数组，
    再从这组一阶边开始往上递推，这一步用私有函数 _first_order_edges。

怎么从 k 阶边建立 k+1 阶边
--------------------------
    两条 k 阶边共享前 k-1 个节点、只在最后一个节点不同，就凑出一个候选；
    再验证这两个最后节点之间真的有边，通过了就是一条 k+1 阶边。
"""

import numpy as np
from numba import njit


INFO = {
    'name': 'higher_edges',
    'params': {'data': '邻接矩阵（方阵）或 (n_edges, k+1) 边数组，两种都接',
               'order': '只取这一阶',
               'max_order': '枚举到这个阶就停',
               'n_node': '节点总数'},
    'returns': 'next_order_edges 给 (n_edges, k+2)，higher_edges 给阶到边的字典或指定阶数组',
    'init': {},
    'init_note': '无状态。核心计算全部 @njit，输入形态自动识别。',
}


# ============================================================ 用户接口

@njit(cache=True)
def next_order_edges(data):
    """建立下一阶边，邻接矩阵或边数组喂哪个都行。

    参数
    ----
    data : ndarray
        邻接矩阵（方阵，存边权）或某一阶边数组 (n_edges, k+1)，内部自动认。

    返回
    ----
    (n_new, k+2) 数组，每行一条下一阶边，没有就返回空数组。
    """
    edges, adj = _prepare(data)
    return _next_order(edges, adj)


def higher_edges(data, order=None, max_order=None):
    """从你给的输入往上枚举建立，阶数自己控制，邻接矩阵或边数组都接。

    参数
    ----
    data : ndarray
        邻接矩阵（方阵）或某一阶边数组 (n_edges, k+1)，列数决定从几阶开始。
    order : int, 可选
        只取这一阶的边数组，网络没有这一阶返回 None。
    max_order : int, 可选
        取全部阶时枚举到这阶就停，不给就一直到顶。

    返回
    ----
    给了 order：返回该阶的边数组（或 None）。
    没给 order：返回 {阶数: 边数组} 字典。

    示例
    ----
        higher_edges(adj)               从邻接矩阵枚举到顶
        higher_edges(e1)                从一阶边枚举到顶
        higher_edges(e3, order=5)       从三阶边递推，只取五阶
        higher_edges(adj, max_order=3)  从邻接矩阵枚举到三阶
    """
    data = np.asarray(data)
    edges, adj = _prepare(data)

    start_order = edges.shape[1] - 1
    result = {start_order: edges}
    cur_edges = edges
    cur = start_order
    target = order if order is not None else max_order

    while cur_edges.shape[0] > 0:
        if target is not None and cur >= target:
            break
        nxt = _next_order(cur_edges, adj)
        if nxt.shape[0] == 0:
            break
        cur += 1
        result[cur] = nxt
        cur_edges = nxt

    if order is not None:
        return result.get(order)
    return result


# ============================================================ 内部私有函数

@njit(cache=True)
def _prepare(data):
    """识别输入是邻接矩阵还是边数组，统一返回 (edges, adj)。

    方阵且里面的值都小于边长，是邻接矩阵，取上三角一阶边；
    否则是边数组，按最大编号推节点数，再从边反推邻接矩阵。
    """
    is_adj = (data.shape[0] == data.shape[1]) and (data.max() < data.shape[0])

    if is_adj:
        adj = data.astype(np.float64)
        edges = _first_order_edges(adj)
        return edges, adj

    edges = data.astype(np.int64)
    n_node = int(edges.max()) + 1
    adj = _adjacency_from_edges(edges, n_node)
    return edges, adj


@njit(cache=True)
def _first_order_edges(adj):
    """邻接矩阵降成一阶边数组，作为逐阶递推的起点，返回 (n_edges, 2)。

    输入是邻接矩阵时，_prepare 先调这里把矩阵变成边数组：
    只取上三角的非零位置，每条无向边只存一次，节点按升序排。
    后面 _next_order 就从这组一阶边开始往上枚举。
    """
    n_node = adj.shape[0]

    count = 0
    for i in range(n_node):
        for j in range(i + 1, n_node):
            if adj[i, j] != 0:
                count += 1

    edges = np.empty((count, 2), dtype=np.int64)
    m = 0
    for i in range(n_node):
        for j in range(i + 1, n_node):
            if adj[i, j] != 0:
                edges[m, 0], edges[m, 1] = i, j
                m += 1
    return edges


@njit(cache=True)
def _adjacency_from_edges(edges, n_node):
    """从边数组反推邻接矩阵，内部用，同一条边里的节点对都标上。"""
    adj = np.zeros((n_node, n_node), dtype=np.float64)
    width = edges.shape[1]
    for m in range(edges.shape[0]):
        for a in range(width):
            for b in range(a + 1, width):
                u, v = edges[m, a], edges[m, b]
                adj[u, v] = 1.0
                adj[v, u] = 1.0
    return adj


@njit(cache=True)
def _next_order(edges, adj):
    """拿着 adj 验证，建立下一阶边。先数数量再分配。"""
    n_edges = edges.shape[0]
    k1 = edges.shape[1]

    count = 0
    for a in range(n_edges):
        for b in range(a + 1, n_edges):
            same_prefix = True
            for p in range(k1 - 1):
                if edges[a, p] != edges[b, p]:
                    same_prefix = False
                    break
            if not same_prefix:
                continue
            if adj[edges[a, k1 - 1], edges[b, k1 - 1]] != 0:
                count += 1

    out = np.empty((count, k1 + 1), dtype=np.int64)
    m = 0
    for a in range(n_edges):
        for b in range(a + 1, n_edges):
            same_prefix = True
            for p in range(k1 - 1):
                if edges[a, p] != edges[b, p]:
                    same_prefix = False
                    break
            if not same_prefix:
                continue
            va, vb = edges[a, k1 - 1], edges[b, k1 - 1]
            if adj[va, vb] != 0:
                for p in range(k1 - 1):
                    out[m, p] = edges[a, p]
                out[m, k1 - 1], out[m, k1] = va, vb
                m += 1
    return out
