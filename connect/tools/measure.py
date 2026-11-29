# encoding: utf-8
"""网络性质：用 networkx 看普通网络，用 xgi 看高阶网络，返回标量字典。

    network_properties(G)    吃 networkx 图，算规模、度、密度、连通、直径、聚类、三角形等
    hypergraph_properties(H) 吃 xgi 超图，算规模、节点度、超边规模、阶数、密度、连通等

两个函数返回的字典里每个 key 的含义，在各自 docstring 的"返回"小节逐个注释，
查某个字段是什么意思直接看那里。

数据从 builders 造好或 datasets 读来，直接喂进来：

    G = dp.load_dataset('karate_club')
    dp.network_properties(G)
"""

import numpy as np


def network_properties(G):
    """普通网络性质速览，吃 networkx 图，返回标量字典。

    参数
    ----
    G : networkx.Graph 或 networkx.DiGraph
        造好或读到的网络，直接喂。

    返回
    ----
    dict，每个 key 一个标量，字段含义如下。

    规模
        n_node   : int，节点数
        n_edge   : int，边数。无向图只数边的条数，不是边表行数，
                   无向边表每条边存两行，这里只算一次
        directed : bool，是否有向
    度
        average_degree : float，所有节点度的平均值
        max_degree     : int，节点度的最大值
    密度与连通
        density      : float，密度，实际边数除以最多可能边数，取值 0 到 1
        is_connected : bool，是否连通。无向看整体连通，有向看强连通
        n_components : int，连通分量数，有向是强连通分量数
    距离
        diameter           : int，直径，任意两点最短距离的最大值，不连通给 None
        average_path_length: float，平均最短路径长度，不连通给 None
    聚集与相关
        average_clustering  : float，平均聚类系数，取值 0 到 1
        n_triangle          : int，网络里三角形的总个数，有向图给 None
        degree_assortativity: float，度同配系数，正值表示度相近的节点倾向相连，
                              小图算不出给 None
    """
    import networkx as nx

    n_node = G.number_of_nodes()
    n_edge = G.number_of_edges()
    directed = G.is_directed()

    deg = dict(G.degree())
    degree_values = np.asarray(list(deg.values()), dtype=np.float64)

    connected = (nx.is_strongly_connected(G) if directed
                 else nx.is_connected(G))
    if connected:
        diameter = nx.diameter(G)
        average_path = nx.average_shortest_path_length(G)
    else:
        diameter, average_path = None, None

    triangles = nx.triangles(G) if not directed else None
    n_triangle = (sum(triangles.values()) // 3 if triangles is not None else None)

    return {
        'n_node': n_node,
        'n_edge': n_edge,
        'directed': directed,
        'density': nx.density(G),
        'average_degree': float(degree_values.mean()) if degree_values.size else 0.0,
        'max_degree': int(degree_values.max()) if degree_values.size else 0,
        'is_connected': bool(connected),
        'n_components': (nx.number_strongly_connected_components(G) if directed
                         else nx.number_connected_components(G)),
        'diameter': diameter,
        'average_path_length': average_path,
        'average_clustering': nx.average_clustering(G),
        'n_triangle': n_triangle,
        'degree_assortativity': _safe(lambda: nx.degree_assortativity_coefficient(G)),
    }


def hypergraph_properties(H):
    """高阶网络性质速览，吃 xgi 超图，返回标量字典。

    参数
    ----
    H : xgi.Hypergraph 或 xgi.SimplicialComplex
        高阶网络，to_xgi 建好或 datasets 读到的直接喂。

    返回
    ----
    dict，每个 key 一个标量，字段含义如下。

    规模与阶
        n_node     : int，节点数
        n_edge     : int，超边条数
        max_order  : int，最大阶，等于最大超边的规模减一，
                     含 3 个节点的超边是二阶
        edge_sizes : list，网络里出现过的超边规模，去重后升序，
                     如 [2, 3] 表示同时有普通边和三元超边
    节点度（一个节点属于几条超边）
        average_degree : float，节点度的平均值
        max_degree     : int，节点度的最大值
    超边规模（一条超边含几个节点）
        average_edge_size : float，超边规模的平均值
        max_edge_size     : int，最大超边规模
        min_edge_size     : int，最小超边规模
    密度与连通
        density           : float，超边密度，实际超边数除以所有可能超边数
                            2^n_node - 1，取值 0 到 1
        incidence_density : float，关联矩阵密度，非零关联数除以
                            节点数乘超边数，取值 0 到 1
        is_connected      : bool，高阶意义下是否连通
        n_components      : int，连通分量数
    聚集与相关
        average_clustering  : float，平均聚类系数，取值 0 到 1
        degree_assortativity: float，度同配系数，小图算不出给 None
    """
    import xgi

    node_degree = H.nodes.degree
    edge_size = H.edges.size

    return {
        'n_node': H.num_nodes,
        'n_edge': H.num_edges,
        'max_order': xgi.max_edge_order(H),
        'edge_sizes': list(xgi.unique_edge_sizes(H)),
        'average_degree': float(node_degree.mean()),
        'max_degree': int(node_degree.max()),
        'average_edge_size': float(edge_size.mean()),
        'max_edge_size': int(edge_size.max()),
        'min_edge_size': int(edge_size.min()),
        'density': xgi.density(H),
        'incidence_density': xgi.incidence_density(H),
        'is_connected': bool(xgi.is_connected(H)),
        'n_components': xgi.number_connected_components(H),
        'average_clustering': float(np.mean(list(xgi.clustering_coefficient(H).values()))),
        'degree_assortativity': _safe(lambda: xgi.degree_assortativity(H)),
    }


def _safe(fn):
    """小图上个别相关系数可能算不出，统一兜底成 None，不让整个性质表报错。"""
    try:
        value = fn()
    except Exception:
        return None
    if value is None:
        return None
    value = np.asarray(value, dtype=np.float64)
    if value.size == 0:
        return None
    value = value.ravel()
    return float(value[0]) if value.size == 1 else value.tolist()
