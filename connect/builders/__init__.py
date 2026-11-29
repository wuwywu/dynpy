# encoding: utf-8
"""builders：自己建立网络，全 numba，零外部库依赖，只处理数组。

每个造图函数三个入口
--------------------
    <name>            普通 Python 入口，dense 在边表和矩阵间切换，交互用
    <name>_edges      @njit，返回边表 (pre_ids, post_ids, weights)
    <name>_matrix     @njit，返回矩阵
要在 njit 并行循环里造图，直接用 _edges 或 _matrix 两个固定类型的函数。

文件分布
--------
    random_graph.py    随机图，random_graph 无向、directed_random_graph 有向
    scale_free.py      无标度图，scale_free
    small_world.py     小世界图，small_world 无向、directed_small_world 有向
    lattice.py         规则拓扑，ring_lattice、directed_ring_lattice、grid_2d、binary_random
    rewiring.py        时变重连，rewire
    multiplex.py       多路复用，multiplex_network
    higher_edges.py    高阶边逐阶建立，next_order_edges、higher_edges
"""

from .random_graph import (
    random_graph, directed_random_graph,
    random_graph_edges, random_graph_matrix,
    directed_random_graph_edges, directed_random_graph_matrix,
    INFO as random_graph_INFO)
from .scale_free import (
    scale_free, scale_free_edges, scale_free_matrix,
    INFO as scale_free_INFO)
from .small_world import (
    small_world, directed_small_world,
    small_world_edges, small_world_matrix,
    directed_small_world_edges, directed_small_world_matrix,
    INFO as small_world_INFO)
from .lattice import (
    ring_lattice, directed_ring_lattice, grid_2d, binary_random,
    ring_lattice_edges, ring_lattice_matrix,
    directed_ring_lattice_edges, directed_ring_lattice_matrix,
    grid_2d_edges, grid_2d_matrix,
    binary_random_edges, binary_random_matrix,
    INFO as lattice_INFO)
from .rewiring import (
    rewire, rewire_edges, rewire_matrix,
    INFO as rewire_INFO)
from .multiplex import (
    multiplex_network, multiplex_edges, multiplex_matrix)
from .higher_edges import next_order_edges, higher_edges

__all__ = [
    # 随机图
    'random_graph', 'directed_random_graph',
    'random_graph_edges', 'random_graph_matrix',
    'directed_random_graph_edges', 'directed_random_graph_matrix',
    # 无标度
    'scale_free', 'scale_free_edges', 'scale_free_matrix',
    # 小世界
    'small_world', 'directed_small_world',
    'small_world_edges', 'small_world_matrix',
    'directed_small_world_edges', 'directed_small_world_matrix',
    # 规则拓扑
    'ring_lattice', 'directed_ring_lattice', 'grid_2d', 'binary_random',
    'ring_lattice_edges', 'ring_lattice_matrix',
    'directed_ring_lattice_edges', 'directed_ring_lattice_matrix',
    'grid_2d_edges', 'grid_2d_matrix',
    'binary_random_edges', 'binary_random_matrix',
    # 时变重连
    'rewire', 'rewire_edges', 'rewire_matrix',
    # 多路复用
    'multiplex_network', 'multiplex_edges', 'multiplex_matrix',
    # 高阶边
    'next_order_edges', 'higher_edges',
    # INFO
    'random_graph_INFO', 'scale_free_INFO', 'small_world_INFO',
    'lattice_INFO', 'rewire_INFO',
]
