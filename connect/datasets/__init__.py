# encoding: utf-8
"""数据读取：三种来源，三个文件，一个总入口。只读本地，不写下载接口。

目录
----
    real_datasets/   所有真实数据就放这一个目录，不再套子目录。
                     两个 .mtx 直接放这里，以后下载的 xgi json 或 networkx 图文件也放这里。

对外函数，用什么库读就返回什么对象
--------------------------------
    available_datasets()     看全部，一个字典装完
    load_dataset(name)       按名字取普通网络，networkx 的返回 nx 图，.mtx 的返回 scipy 矩阵
    load_xgi_dataset(name)   按名字取高阶，返回 xgi.Hypergraph
    load_from_path(path)     给文件路径，按扩展名选读法，返回对应原生对象

读到的对象要接进框架、换表示，全部去 tools：普通网络用 to_dense、to_edge_list，
xgi 对象按阶取节点前ID、节点后ID用 order_edge_ids，边数组转 xgi 用 to_xgi。

三个文件，文件名就是读它的库，一看就知道用什么读真实网络
------
    networkx_real_networks.py   用 networkx 读它自带的四个真实网络，返回 nx 图
    xgi_real_networks.py        用 xgi 读本地高阶 json，返回 xgi 超图
    real_networks.py            读自己下载的 .mtx，返回 scipy 稀疏矩阵

数据自己在浏览器里下，下完放进对应目录，这里不提供下载函数。地址：
    Network Repository              https://networkrepository.com/
    XGI 数据仓库                    https://github.com/xgi-org/xgi-data
networkx 的四个数据集随包自带，不需要下载。
"""

import os

from .networkx_real_networks import (available_networkx_datasets,
                                     load_networkx_dataset, _read_graph_file)
from .xgi_real_networks import (available_xgi_datasets, load_xgi_dataset,
                                _read_xgi_path)
from .real_networks import from_matrix_market, real_data_dir


__all__ = [
    'available_datasets', 'load_dataset', 'load_xgi_dataset', 'load_from_path',
]


# ============================================================ 对外用户接口

def available_datasets(directory=None):
    """看有哪些数据，一个字典装完。

    参数
    ----
    directory : str, 可选
        另外扫一个目录，把里面认得的文件也列进来。

    返回
    ----
    dict，键是名字，值是 {'kind', 'n_node', 'n_edges'}。
    kind 是 networkx、matrix_market、file、xgi 四种。
    """
    out = {}

    for name, info in available_networkx_datasets().items():
        out[name] = {'kind': 'networkx', 'n_node': info['n_node'],
                     'n_edges': info['n_edges']}

    for name, n_node, n_entries in _scan_mtx_dir(DATA_DIR):
        out[name] = {'kind': 'matrix_market', 'n_node': n_node,
                     'n_edges': n_entries}

    for name in available_xgi_datasets():
        out[name] = {'kind': 'xgi', 'n_node': None, 'n_edges': None}

    if directory is not None:
        for name, n_node, n_entries in _scan_mtx_dir(directory):
            out.setdefault(name, {'kind': 'matrix_market', 'n_node': n_node,
                                  'n_edges': n_entries})
        for filename in sorted(os.listdir(directory)):
            if filename.startswith('.'):
                continue
            if filename.endswith('.json'):
                out[filename[:-5]] = {'kind': 'xgi', 'n_node': None,
                                      'n_edges': None,
                                      'path': os.path.join(directory, filename)}
            elif filename.endswith(_GRAPH_SUFFIX):
                out[filename] = {'kind': 'file', 'n_node': None,
                                 'n_edges': None, 'format': 'graph',
                                 'path': os.path.join(directory, filename)}

    return out


def load_from_path(path, **kwargs):
    """给文件路径，按扩展名自动选读法，返回对应原生对象。

    .mtx 默认返回 scipy COO 稀疏矩阵，传 dense=True 返回稠密 ndarray；
    .json 返回 xgi.Hypergraph，
    gml、graphml、edgelist、adjlist 返回 networkx 图。
    """
    suffix = os.path.splitext(path)[1].lower()

    if suffix == '.mtx':
        return from_matrix_market(path, **kwargs)
    if suffix == '.json':
        return _read_xgi_path(path, **kwargs)
    if suffix in _GRAPH_SUFFIX:
        return _read_graph_file(path, **kwargs)

    raise ValueError('不认得 %s 的扩展名，支持 .mtx、.json、%s'
                     % (path, '、'.join(_GRAPH_SUFFIX)))


def load_dataset(name, path=None, **kwargs):
    """按名字取一个普通网络数据集，返回原生对象。

    依次查：networkx 自带的四个、数据目录里的 .mtx、名字本身当路径。
    命中 networkx 的返回 networkx 图，命中 .mtx 默认返回 scipy 稀疏矩阵，
    传 dense=True 则返回稠密 ndarray。
    高阶数据集用 load_xgi_dataset，返回 xgi 超图。
    """
    if name.endswith('.mtx'):
        name = name[:-4]

    # networkx 自带图不接受 dense，先判断名字，命中就走 networkx，不传额外参数
    if name in available_networkx_datasets():
        return load_networkx_dataset(name)

    for directory in (DATA_DIR, path):
        if directory is None:
            continue
        candidate = os.path.join(directory, name + '.mtx')
        if os.path.isfile(candidate):
            return from_matrix_market(candidate, **kwargs)

    file_path = os.path.join(path, name) if path is not None else name
    if os.path.isfile(file_path):
        return load_from_path(file_path, **kwargs)

    raise KeyError('%s 找不到。自带数据用 available_datasets() 查，'
                   '下载的文件给 load_from_path，高阶数据用 load_xgi_dataset。'
                   % name)


# ================================================================ 内部函数

DATA_DIR = real_data_dir()

_GRAPH_SUFFIX = ('.gml', '.graphml', '.xml', '.edgelist', '.adjlist')


def _mtx_size(path):
    """只读文件头拿规模，不解析整个矩阵。"""
    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                n_node = int(parts[0])
                n_entries = int(parts[2]) if len(parts) >= 3 else None
                return n_node, n_entries
    return None, None


def _scan_mtx_dir(directory):
    """扫一个目录里的 .mtx，给 (名字, 节点数, 元素数)。"""
    if not os.path.isdir(directory):
        return []
    found = []
    for filename in sorted(os.listdir(directory)):
        if filename.startswith('.') or not filename.endswith('.mtx'):
            continue
        n_node, n_entries = _mtx_size(os.path.join(directory, filename))
        found.append((filename[:-4], n_node, n_entries))
    return found
