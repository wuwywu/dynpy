# encoding: utf-8
"""画网络图：用 networkx 画普通网络，用 xgi 画高阶网络，基于 matplotlib。

    draw_network(G)                 普通网络，节点按度着色，有向自动带箭头
    draw_hypergraph(H)              超图，超边画成半透明区域，节点按度着色
    draw_hypergraph_bipartite(H)    二部图画，节点和超边各一侧

要并排画多个，自己建 fig 后把 ax 传进来。图里有中文先调 dp.plotting.setup_plot_fonts()。
"""

import numpy as np


def draw_network(G, ax=None, layout='spring', with_labels=None, seed=1):
    """画一个 networkx 图。

    节点颜色按度映射，边画灰色，有向图自动出箭头。
    layout 可选 spring、circular、kamada_kawai、spectral、random。
    with_labels 不给时，节点不超过 40 个就自动显示标签。
    """
    import networkx as nx
    pos = _nx_layout(nx, G, layout, seed)

    if with_labels is None:
        with_labels = G.number_of_nodes() <= 40

    deg = np.asarray([d for _, d in G.degree()], dtype=np.float64)
    options = dict(
        node_color=deg, cmap='viridis',
        node_size=120, edge_color='tab:gray', width=0.6,
        arrows=G.is_directed(),
        with_labels=with_labels, font_size=8)
    if G.is_directed():
        options['arrowsize'] = 8
    nx.draw(G, pos, ax=ax, **options)


def draw_hypergraph(H, ax=None, layout='weighted_barycenter',
                    node_labels=False, hyperedge_labels=False, hull=False):
    """画一个 xgi 超图。

    节点按度着色，二元边直接连线，含三个点以上的超边画成半透明区域。
    layout 可选 weighted_barycenter、barycenter、pairwise、circular，都返回节点位置字典。
    打开 hull 会把每条超边再圈成凸包，标签开关分别控制节点和超边。
    """
    import xgi
    pos = _xgi_layout(xgi, H, layout)
    xgi.draw(H, pos=pos, ax=ax,
             node_fc=H.nodes.degree, node_fc_cmap='viridis',
             node_labels=node_labels, hyperedge_labels=hyperedge_labels,
             hull=hull)


def draw_hypergraph_bipartite(H, ax=None, node_labels=False):
    """把超图当二部图画：节点一侧、超边一侧，连线表示归属。

    用 bipartite 布局，位置同时含节点和超边，适合看每个节点属于哪几条超边。
    """
    import xgi
    pos = xgi.bipartite_spring_layout(H)
    xgi.draw_bipartite(H, pos=pos, ax=ax, node_labels=node_labels)


def _nx_layout(nx, G, layout, seed):
    if layout == 'spring':
        return nx.spring_layout(G, seed=seed)
    if layout == 'circular':
        return nx.circular_layout(G)
    if layout == 'kamada_kawai':
        return nx.kamada_kawai_layout(G)
    if layout == 'spectral':
        return nx.spectral_layout(G)
    if layout == 'random':
        return nx.random_layout(G, seed=seed)
    raise ValueError('不认识布局 %s，可选 spring、circular、kamada_kawai、'
                     'spectral、random' % layout)


def _xgi_layout(xgi, H, layout):
    table = {
        'weighted_barycenter': xgi.weighted_barycenter_spring_layout,
        'barycenter': xgi.barycenter_spring_layout,
        'pairwise': xgi.pairwise_spring_layout,
        'circular': xgi.circular_layout,
    }
    if layout not in table:
        raise ValueError('不认识布局 %s，可选 %s'
                         % (layout, '、'.join(table)))
    return table[layout](H)
