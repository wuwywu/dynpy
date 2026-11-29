# encoding: utf-8
"""直接读取自己下载的 mtx 真实网络，并说清楚下载地址。只管读本地，不写下载接口。

数据自己在浏览器里下，下完放进 real_data_dir() 或给路径，这里负责读。
所有真实数据都在 real_datasets 这一个目录里，不再套子目录。
下载地址（Network Repository，Network Data Repository，Rossi & Ahmed）：

    主站                https://networkrepository.com/
    celegansneural     https://networkrepository.com/celegansneural.php
                        线虫 C. Elegans 的真实神经元网络，有向加权，297 节点
    power-US-Grid      https://networkrepository.com/power-US-Grid.php
                        美国电力网络，无向，4941 节点

在数据集页面点下载，选 Matrix Market 格式，拿到的是 .mtx（可能压在 zip 里，解压即可）。

就一个对外读取函数，dense 参数控制稀疏还是稠密
----------------------------------------------
    from_matrix_market(path, dense=False)
    dense=False 返回 scipy COO 稀疏矩阵，dense=True 返回稠密 numpy ndarray

dense=False 拿到的是原生 scipy 稀疏矩阵，可以直接用 scipy 的全部方法。
要转成框架边表接耦合，用 tools/convert.py 里的 from_networkx，
或自己从矩阵的 row、col、data 取边。
"""

import os


INFO = {
    'name': 'real_networks',
    'params': {'path': '文件路径'},
    'returns': 'dense=False 给 scipy COO 稀疏矩阵，dense=True 给 numpy ndarray',
    'init': {},
    'init_note': '无状态。读 .mtx 要 scipy。',
}


# ============================================================ 对外用户接口

def from_matrix_market(path, dense=False):
    """读一个 .mtx 文件，一个参数控制返回稀疏还是稠密。

    矩阵的 row、col 是边的两端，data 是权重。
    文件头写 symmetric 的矩阵本身只存上三角，展开后两个方向都在。

    参数
    ----
    path : str
        .mtx 文件路径。
    dense : bool
        False（默认）返回 scipy COO 稀疏矩阵；
        True 返回稠密 numpy ndarray，小规模网络或要直接按行列取时用。

    返回
    ----
    dense=False : scipy.sparse.coo_matrix
    dense=True  : numpy.ndarray
    """
    matrix = _mmread(path).tocoo()
    if dense:
        return matrix.toarray()
    return matrix


# ================================================================ 内部函数

REAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'real_datasets')


def real_data_dir(directory=None):
    """数据放哪个目录，所有真实数据都在这一个目录里。"""
    return REAL_DIR if directory is None else directory


def _mmread(path):
    try:
        from scipy.io import mmread
    except ImportError as exc:
        raise ImportError('读 .mtx 要用 scipy，先 pip install scipy') from exc
    return mmread(path)


def _is_symmetric_header(path):
    """看文件头第一行是不是写着 symmetric。"""
    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
        return 'symmetric' in fh.readline().lower()
