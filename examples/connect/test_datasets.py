# encoding: utf-8
"""datasets 示例：用什么库读就返回什么对象，nx 图、xgi 超图、scipy 矩阵。"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy import sparse
import dynpy as dp

dp.plotting.setup_plot_fonts()

print('可用数据')
for name, info in dp.available_datasets().items():
    print('  %-22s %-13s n_node %-6s n_edges %s'
          % (name, info['kind'], info['n_node'], info['n_edges']))


# 三个网络：两个 networkx 图，一个 scipy 矩阵
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for col, name in enumerate(['karate_club', 'celegansneural', 'les_miserables']):
    obj = dp.load_dataset(name)
    print('%s  返回类型 %s' % (name, type(obj).__name__))

    # 稀疏矩阵画图前包一层 DiGraph，networkx 图直接用
    G = nx.DiGraph(obj) if sparse.issparse(obj) else obj
    n_node = G.number_of_nodes()
    n_edge = G.number_of_edges()
    directed = G.is_directed()
    deg = dict(G.degree())
    print('  %d 节点  %d 边  %s  最大度 %d'
          % (n_node, n_edge, '有向' if directed else '无向', max(deg.values())))

    pos_dict = nx.spring_layout(G, seed=1)
    pos = np.array([pos_dict[i] for i in G.nodes])

    ax[col].scatter(pos[:, 0], pos[:, 1],
                    s=np.minimum(list(deg.values()), 20) * 6 + 6,
                    c=list(deg.values()), cmap='viridis', zorder=3)
    step = max(1, G.number_of_edges() // 400)
    edges = list(G.edges)[::step]
    for u, v in edges:
        ax[col].plot([pos_dict[u][0], pos_dict[v][0]],
                     [pos_dict[u][1], pos_dict[v][1]],
                     color='tab:gray', lw=0.3, alpha=0.5, zorder=1)
    if n_node <= 40:
        for v in G.nodes:
            ax[col].annotate(str(v), pos_dict[v], fontsize=6, ha='center')
    ax[col].set_title('%s  n_node=%d' % (name, n_node))
    ax[col].axis('off')

# 自己下载的 mtx：返回 scipy 稀疏矩阵
tmp = os.path.join(tempfile.mkdtemp(prefix='dynpy_'), 'edges.mtx')
with open(tmp, 'w', encoding='utf-8') as fh:
    fh.write('%%MatrixMarket matrix coordinate real symmetric\n')
    fh.write('3 3 3\n1 2 1.0\n2 3 2.0\n1 3 0.5\n')
A = dp.load_from_path(tmp)
print('本地 mtx  返回类型 %s  形状 %s  非零 %d  权重和 %.1f'
      % (type(A).__name__, A.shape, A.nnz, A.data.sum()))

# 同一个 mtx，dense=True 返回稠密 ndarray，稀疏和稠密数值一致
D = dp.load_from_path(tmp, dense=True)
print('dense=True 返回类型 %s，和稀疏一致：%s'
      % (type(D).__name__, (A.toarray() == D).all()))

# 需要框架边表接耦合时，用 from_networkx 转换，weight_attr 指定读哪个边属性
G = nx.Graph(A)
pre_ids, post_ids, weights, names = dp.from_networkx(G, weight_attr='weight')
print('转边表  %d 行  权重和 %.1f' % (pre_ids.size, weights.sum()))

# 用 networkx 和 xgi 查看各种网络性质，返回标量字典
print('普通网络性质')
for k, v in dp.network_properties(dp.load_dataset('karate_club')).items():
    print('  %-18s %s' % (k, v))

import xgi
H = xgi.Hypergraph([[0, 1, 2], [2, 3], [1, 3, 4], [0, 4]])
print('高阶网络性质')
for k, v in dp.hypergraph_properties(H).items():
    print('  %-18s %s' % (k, v))

# 数据自己在浏览器里下，这里不提供下载函数
# Network Repository: https://networkrepository.com/
# XGI 数据仓库: https://github.com/xgi-org/xgi-data

plt.tight_layout()
plt.show()
