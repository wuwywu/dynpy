# encoding: utf-8
"""用 networkx 读它自带的真实网络：展示数据信息，按名字取数据。

这里只读取，不做转换。读到的 nx 图要转框架边表，去 tools/convert.py 的
from_networkx、to_networkx。

networkx 自带四个真实网络，离线就有，节点带真实名字，都是真实社会网络：

    karate_club             空手道俱乐部，34 个节点，78 条边
    davis_southern_women    南方女性社交，32 个节点，89 条边
    florentine_families     佛罗伦萨家族，15 个节点，20 条边
    les_miserables          悲惨世界人物，77 个节点，254 条边

就两个对外函数，放在最前面，返回的就是 networkx 图对象
------------------------------------------------------
    available_networkx_datasets()   展示四个的节点数、边数、是否有向
    load_networkx_dataset(name)     按名字取，返回 networkx.Graph 或 DiGraph

拿到的是原生 networkx 对象，可以直接用 networkx 的全部方法。
"""

import os

INFO = {
    'name': 'networkx_real_networks',
    'params': {'name': '数据集名'},
    'returns': 'networkx 图对象',
    'init': {},
    'init_note': '无状态。需要 networkx。',
}


# ============================================================ 对外用户接口

def available_networkx_datasets():
    """展示四个自带网络的信息，返回 {名字: {'n_node', 'n_edges', 'directed'}}。"""
    out = {}
    for name, factory in _factories().items():
        G = factory()
        out[name] = {
            'n_node': int(G.number_of_nodes()),
            'n_edges': int(G.number_of_edges()),
            'directed': bool(G.is_directed()),
        }
    return out


def load_networkx_dataset(name):
    """按名字取一个自带网络，直接返回 networkx 图对象。

    名字见 available_networkx_datasets()，取错会列出可选名字。
    """
    factories = _factories()
    if name not in factories:
        raise KeyError('没有 %s，可选：%s' % (name, ', '.join(sorted(factories))))
    return factories[name]()


# ================================================================ 内部函数

def _networkx():
    """延迟导入 networkx，没装时给出明确提示。"""
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError('要先 pip install networkx') from exc
    return nx


def _factories():
    """名字到 networkx 构造函数。"""
    nx = _networkx()
    return {
        'karate_club': nx.karate_club_graph,
        'davis_southern_women': nx.davis_southern_women_graph,
        'florentine_families': nx.florentine_families_graph,
        'les_miserables': nx.les_miserables_graph,
    }


def _read_graph_file(path):
    """按扩展名读一个 networkx 格式文件，直接返回 networkx 图，给 load_from_path 用。

    支持 gml、graphml、edgelist、adjlist。
    """
    nx = _networkx()
    suffix = os.path.splitext(path)[1].lower()
    if suffix == '.gml':
        return nx.read_gml(path)
    if suffix in ('.graphml', '.xml'):
        return nx.read_graphml(path)
    if suffix == '.adjlist':
        return nx.read_adjlist(path)
    return nx.read_edgelist(path, comments='#', delimiter=None, data=True)
