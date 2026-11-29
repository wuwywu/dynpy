# encoding: utf-8
"""用 xgi 读本地真实高阶网络：展示数据信息，按名字取数据。只读本地，不写下载接口。

这里只做数据导入和读取，不做任何转换。拿到的是原生 xgi 对象，xgi 的全部方法
都能直接用。xgi 对象与框架数组之间的互转是转换动作，放在 tools 里。

一条超边含多个节点，是真实的高阶关系。数据自己在浏览器里下，下完把 json 放进
xgi_data_dir()，这里负责读。下载地址：

    XGI 数据仓库   https://github.com/xgi-org/xgi-data
    官方清单索引   https://raw.githubusercontent.com/xgi-org/xgi-data/main/index.json
    索引是一个字典，键就是数据集名，下载对应的 json 即可

对外函数
--------
    available_xgi_datasets()   展示目录里有哪些 json
    load_xgi_dataset(name)     按名字取，返回 xgi.Hypergraph
"""

import os

import xgi


INFO = {
    'name': 'xgi_real_networks',
    'params': {'name': '数据集名', 'nodetype': '节点标签类型',
               'edgetype': '超边标签类型', 'max_order': '只保留不超过这个阶的超边'},
    'returns': 'xgi.Hypergraph 超图对象',
    'init': {},
    'init_note': '无状态。需要 xgi，只读本地，不联网。',
}


# ============================================================ 对外用户接口

def available_xgi_datasets(directory=None):
    """展示目录里有哪些高阶 json，返回数据集名列表。只扫本地，不联网。"""
    directory = xgi_data_dir(directory)
    if not os.path.isdir(directory):
        return []
    return sorted(f[:-5] for f in os.listdir(directory)
                  if f.endswith('.json') and not f.startswith('.'))


def load_xgi_dataset(name, path=None, nodetype=None, edgetype=None,
                     max_order=None):
    """按名字取一个本地高阶数据集，直接返回 xgi.Hypergraph。

    只读本地，文件不存在会报明确错误并列出可选名字，不自动联网。
    """
    if name.endswith('.json'):
        name = name[:-5]
    directory = xgi_data_dir(path)
    local_file = os.path.join(directory, name + '.json')

    if not os.path.isfile(local_file):
        raise KeyError('本地没有 %s，先从 XGI 数据仓库下载 json 放进 %s，'
                       '现有：%s' % (name, directory,
                                     ', '.join(available_xgi_datasets(directory)) or '空'))
    return _read_xgi_path(local_file, nodetype=nodetype, edgetype=edgetype,
                          max_order=max_order)


# ================================================================ 内部函数

def xgi_data_dir(directory=None):
    """xgi 数据放哪个目录，默认与其他数据放在一起。"""
    if directory is not None:
        return directory
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'real_datasets')


def _read_xgi_path(path, nodetype=None, edgetype=None, max_order=None):
    """读一个本地 xgi json，直接返回 xgi.Hypergraph，给 load_from_path 用。"""
    name = os.path.splitext(os.path.basename(path))[0]
    return xgi.load_xgi_data(name, read=True, path=os.path.dirname(path),
                             nodetype=nodetype, edgetype=edgetype,
                             max_order=max_order)
