# encoding: utf-8
"""拉普拉斯矩阵：自写的 numba 方法和外部库方法都在这，按手头数据选。

普通网络
--------
    laplacian(pre_ids, post_ids, weights, n_node)      自写 numba，吃框架边表，返回稠密矩阵
    networkx_laplacian(G, normalized)    直接调 networkx，吃 nx 图，返回稀疏矩阵

高阶网络
--------
    laplacian_from_tensor(T)             自写 numba，吃高阶邻接张量
    laplacian_from_hyperedges(n_node, e) 自写 numba，吃超边数组，团展开
    xgi_laplacian(H, order, ...)         调 xgi 单阶拉普拉斯，吃 xgi 超图
    xgi_multiorder_laplacian(H, ...)     调 xgi 多阶混合拉普拉斯，吃 xgi 超图
    xgi_normalized_laplacian(H, ...)     调 xgi 归一化拉普拉斯，吃 xgi 超图

xgi 拉普拉斯三种口径，区别在除什么
--------------------------------
    xgi_laplacian：单阶 L_d = d*K - A，rescale_per_node=True 时除以阶数 d。
    xgi_multiorder_laplacian：各阶加权后按该阶平均度归一，再叠加。
    xgi_normalized_laplacian：除节点度平方根和超边规模，有孤立节点会报错。
自写与外部库结果已对拍一致，注意权重口径：外部库默认读边的权重，
自写吃的边表权重取决于 from_networkx 有没有传 weight_attr，口径对齐才一致。
Hodge 拉普拉斯要喂 xgi.SimplicialComplex，直接在 xgi 对象上用，不在这包一层。
"""

import numpy as np
from numba import njit


# ============================================================ 普通网络，自写 numba

@njit(cache=True)
def laplacian(pre_ids, post_ids, weights, n_node):
    """边表算图拉普拉斯 L = D - A，返回稠密 (n_node, n_node) 矩阵。

    先建邻接矩阵，度取每行的和放在对角，再减去邻接。
    无向图边表存两个方向，行和就是节点的度。
    """
    A = np.zeros((n_node, n_node))
    for i in range(pre_ids.size):
        A[pre_ids[i], post_ids[i]] += weights[i]

    L = np.zeros((n_node, n_node))
    for i in range(n_node):
        degree = 0.0
        for j in range(n_node):
            degree += A[i, j]
        for j in range(n_node):
            L[i, j] = -A[i, j]
        L[i, i] = degree
    return L


def networkx_laplacian(G, normalized=False):
    """用 networkx 算拉普拉斯，吃 nx 图，返回稀疏矩阵。

    normalized=False 给组合拉普拉斯 L = D - A，True 给归一化拉普拉斯。
    默认读边的 weight 属性，是加权拉普拉斯，要和自写对拍就对齐边表权重口径。
    """
    import networkx as nx
    if normalized:
        return nx.normalized_laplacian_matrix(G)
    return nx.laplacian_matrix(G)


# ============================================================ 高阶网络，自写 numba

@njit(cache=True)
def laplacian_from_tensor(A):
    """从 (d+1) 阶邻接张量算广义拉普拉斯，返回 (L, Ki, Kij)。

    L 是 (n_node, n_node) 广义拉普拉斯，Ki 是节点的 d 阶度（除以 d!），
    Kij 是节点对共现（除以 (d-1)!）。用线性索引遍历张量，纯循环。
    """
    D = A.ndim
    n_node = A.shape[0]
    d = D - 1

    fact_d = 1
    for k in range(2, d + 1):
        fact_d *= k

    fact_d1 = 1
    for k in range(2, d):
        fact_d1 *= k
    if d == 1:
        fact_d1 = 1

    Ki = np.zeros(n_node, dtype=np.float64)
    Kij = np.zeros((n_node, n_node), dtype=np.float64)

    A_flat = A.ravel()
    total = A_flat.size
    idx = np.empty(D, dtype=np.int64)

    for p in range(total):
        v = A_flat[p]
        r = p
        for dim in range(D - 1, -1, -1):
            idx[dim] = r % n_node
            r //= n_node

        i0 = idx[0]
        j0 = idx[1]
        Ki[i0] += v
        Kij[i0, j0] += v

    Ki = Ki / fact_d
    Kij = Kij / fact_d1

    L = np.zeros((n_node, n_node), dtype=np.float64)
    for i in range(n_node):
        for j in range(n_node):
            if i != j:
                L[i, j] = -fact_d1 * Kij[i, j]
            else:
                L[i, j] = fact_d * Ki[i]

    return L, Ki, Kij


@njit(cache=True)
def laplacian_from_hyperedges(n_node, hyperedges, weights=None):
    """从等阶超边数组按团展开算拉普拉斯，返回 (A, D, L) 三个 (n_node, n_node) 矩阵。

    一条超边里每两个节点之间都加一条边，所以叫团展开。
    weights 不给就每条超边权重 1。
    """
    n_hyperedge = hyperedges.shape[0]
    k = hyperedges.shape[1]

    A = np.zeros((n_node, n_node), dtype=np.float64)
    for e in range(n_hyperedge):
        edge_weight = 1.0 if weights is None else float(weights[e])
        for i in range(k):
            u = hyperedges[e, i]
            for j in range(i + 1, k):
                v = hyperedges[e, j]
                A[u, v] += edge_weight
                A[v, u] += edge_weight

    degree = np.zeros(n_node, dtype=np.float64)
    for i in range(n_node):
        s = 0.0
        for j in range(n_node):
            s += A[i, j]
        degree[i] = s

    D = np.zeros((n_node, n_node), dtype=np.float64)
    for i in range(n_node):
        D[i, i] = degree[i]

    L = np.zeros((n_node, n_node), dtype=np.float64)
    for i in range(n_node):
        for j in range(n_node):
            L[i, j] = D[i, j] - A[i, j]

    return A, D, L


def xgi_laplacian(H, order=1, sparse=False, rescale_per_node=False):
    """用 xgi 算单阶拉普拉斯，吃 xgi 超图，默认返回稠密 ndarray。

    参数
    ----
    H : xgi.Hypergraph
        xgi 超图，xgi 数据集读到的对象直接喂。
    order : int
        考虑几阶相互作用，order=1 是普通图拉普拉斯，order=2 只看二阶边。
    sparse : bool
        True 返回 scipy 稀疏矩阵，False（默认）返回 numpy 稠密矩阵。
    rescale_per_node : bool
        原始公式是 L_d = d*K - A。True 时除以阶数 d，变成 K - A/d，
        这就是"要不要除阶数"的开关。

    说明
    ----
    要和自写对拍就对齐权重口径，默认读边权。
    """
    import xgi
    return xgi.laplacian(H, order=order, sparse=sparse,
                         rescale_per_node=rescale_per_node)


def xgi_multiorder_laplacian(H, orders, weights, sparse=False,
                             rescale_per_node=False):
    """用 xgi 算多阶混合拉普拉斯，把各阶按权重合成一个矩阵。

    参数
    ----
    H : xgi.Hypergraph
        xgi 超图。
    orders : 序列
        要混合的阶，如 [1, 2, 3]。
    weights : 序列
        各阶的耦合强度，长度和 orders 相同。
    sparse : bool
        True 返回稀疏矩阵，False 返回稠密矩阵。
    rescale_per_node : bool
        各阶单拉普拉斯是否先除以自身阶数。

    说明
    ----
    每一阶先按该阶平均度归一，再乘权重叠加，避免高阶边数少却被淹没。
    某一阶没有边时，xgi 会警告并把那一阶贡献当 0。
    """
    import xgi
    return xgi.multiorder_laplacian(
        H, list(orders), list(weights), sparse=sparse,
        rescale_per_node=rescale_per_node)


def xgi_normalized_laplacian(H, weighted=False, sparse=True):
    """用 xgi 算归一化拉普拉斯，吃 xgi 超图，默认返回稀疏矩阵。

    参数
    ----
    H : xgi.Hypergraph
        xgi 超图。
    weighted : bool
        True 读超边自身的 weight，False（默认）每条超边权重都按 1。
    sparse : bool
        True（默认）返回稀疏矩阵，False 返回稠密矩阵。

    说明
    ----
    公式里除节点度的平方根和超边规模，让大小不同的超边可比，
    所以有孤立节点（度为 0）时 xgi 直接报错，不是这里的 bug。
    """
    import xgi
    return xgi.normalized_hypergraph_laplacian(
        H, weighted=weighted, sparse=sparse)
