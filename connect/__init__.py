# encoding: utf-8
"""connect 层：按动作阶段分三块，先得到网络，再分析网络，职责不交叉。

    builders/   建立网络，numba 核心零外部库，返回边表或矩阵
    datasets/   读取真实网络，用 networkx、xgi、scipy 读，返回原生对象
    tools/      拿到网络后的全部分析与转换：表示转换、性质、拉普拉斯、画图

每个造图函数三个入口
--------------------
    <name>            普通 Python 入口，dense 在边表和矩阵间切换，交互用
    <name>_edges      @njit，返回边表 (pre_ids, post_ids, weights)
    <name>_matrix     @njit，返回矩阵
要在 njit 并行循环里造图，直接用 _edges 或 _matrix 两个固定类型的函数。

边表约定
--------
    pre_ids   起点编号，int64
    post_ids  终点编号，int64
    weights   权重，float64
无向图每条边存两次，i -> j 和 j -> i 各一行。

INFO 字典
---------
每个造图模块带一个 INFO，字段固定：name、params、returns、init、init_note。
"""

from .builders import (
    # 普通造图
    random_graph, directed_random_graph, scale_free,
    small_world, directed_small_world,
    ring_lattice, directed_ring_lattice, grid_2d,
    binary_random, rewire,
    # 随机图 njit
    random_graph_edges, random_graph_matrix,
    directed_random_graph_edges, directed_random_graph_matrix,
    # 无标度 njit
    scale_free_edges, scale_free_matrix,
    # 小世界 njit
    small_world_edges, small_world_matrix,
    directed_small_world_edges, directed_small_world_matrix,
    # 规则拓扑 njit
    ring_lattice_edges, ring_lattice_matrix,
    directed_ring_lattice_edges, directed_ring_lattice_matrix,
    grid_2d_edges, grid_2d_matrix,
    binary_random_edges, binary_random_matrix,
    # 时变重连 njit
    rewire_edges, rewire_matrix,
    # 多路复用
    multiplex_network, multiplex_edges, multiplex_matrix,
    # 高阶边逐阶建立
    next_order_edges, higher_edges,
    # INFO
    random_graph_INFO, scale_free_INFO, small_world_INFO,
    lattice_INFO, rewire_INFO,
)

from .tools import (
    # 边表与矩阵互转
    to_dense, to_edge_list, summary,
    # networkx 互转
    from_networkx, to_networkx,
    # 边数组转 xgi
    to_xgi,
    # 高阶按阶取节点前ID、节点后ID
    order_edge_ids, edges_tensor,
    # 高阶 njit，固定吃数组
    order_edge_ids_from_edges, edges_tensor_flat,
    # 性质
    network_properties, hypergraph_properties,
    # 拉普拉斯
    laplacian, networkx_laplacian,
    laplacian_from_tensor, laplacian_from_hyperedges,
    xgi_laplacian, xgi_multiorder_laplacian, xgi_normalized_laplacian,
    # 画图
    draw_network, draw_hypergraph, draw_hypergraph_bipartite,
    # INFO
    convert_INFO,
)

from .datasets import (available_datasets, load_dataset, load_xgi_dataset,
                       load_from_path)

__all__ = [
    # 造图普通入口
    'random_graph', 'directed_random_graph', 'scale_free',
    'small_world', 'directed_small_world',
    'ring_lattice', 'directed_ring_lattice', 'grid_2d',
    'binary_random', 'rewire',
    # 随机图 njit
    'random_graph_edges', 'random_graph_matrix',
    'directed_random_graph_edges', 'directed_random_graph_matrix',
    # 无标度 njit
    'scale_free_edges', 'scale_free_matrix',
    # 小世界 njit
    'small_world_edges', 'small_world_matrix',
    'directed_small_world_edges', 'directed_small_world_matrix',
    # 规则拓扑 njit
    'ring_lattice_edges', 'ring_lattice_matrix',
    'directed_ring_lattice_edges', 'directed_ring_lattice_matrix',
    'grid_2d_edges', 'grid_2d_matrix',
    'binary_random_edges', 'binary_random_matrix',
    # 时变重连 njit
    'rewire_edges', 'rewire_matrix',
    # 多路复用
    'multiplex_network', 'multiplex_edges', 'multiplex_matrix',
    # networkx 互转
    'from_networkx', 'to_networkx',
    # 高阶边逐阶建立
    'next_order_edges', 'higher_edges',
    # 边数组转 xgi
    'to_xgi',
    # 高阶按阶取节点前ID、节点后ID
    'order_edge_ids', 'edges_tensor',
    # 高阶 njit，固定吃数组
    'order_edge_ids_from_edges', 'edges_tensor_flat',
    # 边表与矩阵互转
    'to_dense', 'to_edge_list', 'summary',
    # 性质
    'network_properties', 'hypergraph_properties',
    # 拉普拉斯
    'laplacian', 'networkx_laplacian',
    'laplacian_from_tensor', 'laplacian_from_hyperedges',
    'xgi_laplacian', 'xgi_multiorder_laplacian', 'xgi_normalized_laplacian',
    # 画图
    'draw_network', 'draw_hypergraph', 'draw_hypergraph_bipartite',
    # 数据读取
    'available_datasets', 'load_dataset', 'load_xgi_dataset', 'load_from_path',
    # INFO
    'random_graph_INFO', 'scale_free_INFO', 'small_world_INFO',
    'lattice_INFO', 'rewire_INFO', 'convert_INFO',
]
