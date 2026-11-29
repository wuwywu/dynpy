# encoding: utf-8
"""tools：拿到网络之后的分析工具，按动作分五个文件，自写 numba 和外部库都有。

    convert.py       表示转换：边表与矩阵互转 to_dense、to_edge_list、summary，
                     networkx 互转 from_networkx、to_networkx，
                     边数组转 xgi 对象 to_xgi
    higher_order.py  高阶按阶取节点前ID、节点后ID：order_edge_ids，
                     高阶邻接张量 edges_tensor
    measure.py       网络性质，network_properties 用 networkx、hypergraph_properties 用 xgi
    laplacian.py     拉普拉斯，自写 numba 的 laplacian、laplacian_from_tensor、
                     laplacian_from_hyperedges，外部库的 networkx_laplacian、
                     xgi_laplacian、xgi_multiorder_laplacian、xgi_normalized_laplacian
    drawing.py       画图，draw_network 用 networkx，draw_hypergraph、
                     draw_hypergraph_bipartite 用 xgi

自写 numba 函数只吃数组，外部库函数吃 nx 或 xgi 原生对象，按手头数据选对应入口。
builders 只建立、datasets 只读取，所有转换和分析都在这一层。
"""

from .convert import (
    to_dense, to_edge_list, summary,
    from_networkx, to_networkx,
    to_xgi,
    INFO as convert_INFO,
)
from .higher_order import (
    order_edge_ids, edges_tensor,
    order_edge_ids_from_edges, edges_tensor_flat,
)
from .measure import network_properties, hypergraph_properties
from .laplacian import (
    laplacian, networkx_laplacian,
    laplacian_from_tensor, laplacian_from_hyperedges,
    xgi_laplacian, xgi_multiorder_laplacian, xgi_normalized_laplacian,
)
from .drawing import (draw_network, draw_hypergraph,
                      draw_hypergraph_bipartite)

__all__ = [
    # 边表与矩阵互转
    'to_dense', 'to_edge_list', 'summary',
    # networkx 互转
    'from_networkx', 'to_networkx',
    # 边数组转 xgi
    'to_xgi',
    # 高阶按阶取节点前ID、节点后ID
    'order_edge_ids', 'edges_tensor',
    # 高阶 njit，固定吃数组
    'order_edge_ids_from_edges', 'edges_tensor_flat',
    # 性质
    'network_properties', 'hypergraph_properties',
    # 拉普拉斯
    'laplacian', 'networkx_laplacian',
    'laplacian_from_tensor', 'laplacian_from_hyperedges',
    'xgi_laplacian', 'xgi_multiorder_laplacian', 'xgi_normalized_laplacian',
    # 画图
    'draw_network', 'draw_hypergraph', 'draw_hypergraph_bipartite',
    # INFO
    'convert_INFO',
]
