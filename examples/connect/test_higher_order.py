# encoding: utf-8
"""高阶示例，只演示三件事：逐阶建边、边转 XGI、按阶取节点前ID和节点后ID。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

# 第一件：邻接矩阵逐阶建边，K4 有一阶、二阶、三阶
adj = np.ones((4, 4)) - np.eye(4)
all_edges = dp.higher_edges(adj)
print('各阶边数', {o: e.shape[0] for o, e in all_edges.items()})

# 从任一阶边也能往上，单步找下一阶
e2 = dp.next_order_edges(all_edges[1])
print('单步找二阶', e2.tolist())

# 第二件：所有边转 XGI，默认建单纯复形，xgi 自动补低阶闭合
S = dp.to_xgi(all_edges)
print('xgi 复形', type(S).__name__, '最大阶', S.edges.order.max())

# 同一组边建超图，不要求闭合
H = dp.to_xgi(all_edges, simplicial=False)
print('xgi 超图', type(H).__name__, '超边数', H.num_edges)

# 转 XGI 时可以带权重，全阶字典按阶给，权重存在 xgi 的 weight 属性上
edge_weights = {1: np.full(all_edges[1].shape[0], 0.5),
                2: np.arange(1, 5, dtype=np.float64) * 0.1,
                3: np.array([0.9])}
Sw = dp.to_xgi(all_edges, weights=edge_weights)
w2_read = [Sw.edges[e]['weight'] for e in Sw.edges.filterby('order', 2)]
print('带权复形，二阶边权重', sorted(w2_read))

# 第三件：指定阶，每条边枚举全部 (order+1)! 个有向排列
# 节点前ID几阶就几列，节点后ID一列，一阶2种、二阶6种、三阶24种
for o in sorted(all_edges):
    pre_ids, post_ids = dp.order_edge_ids(all_edges, order=o)
    print('边数组 阶', o, '前节点', pre_ids.shape, '后节点', post_ids.shape)

# 直接喂 XGI 对象也一样，复形和超图都能喂
for o in (1, 2, 3):
    pre_ids, post_ids = dp.order_edge_ids(S, order=o)
    print('xgi 阶', o, '前节点', pre_ids.shape, '后节点', post_ids.shape)

# 单条二阶边 [0,1,2] 有 6 个排列，看具体内容
pre2, post2 = dp.order_edge_ids(all_edges[2][0:1], order=2)
print('单条二阶边 6 个排列，前节点\n', pre2)
print('后节点', post2)

# 高阶拉普拉斯：二阶边建通用张量，和团展开结果一致
order2 = dp.higher_edges(adj, order=2)
T = dp.edges_tensor(4, order2)
L, Ki, Kij = dp.laplacian_from_tensor(T)
A2, D2, L2 = dp.laplacian_from_hyperedges(4, order2)
print('张量与团展开拉普拉斯一致', np.allclose(L, L2))

# 画图：同一组边，复形和二部图两种看法
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
dp.draw_hypergraph(S, ax=ax[0], node_labels=True)
ax[0].set_title('边转 XGI 单纯复形')
dp.draw_hypergraph_bipartite(H, ax=ax[1], node_labels=True)
ax[1].set_title('同一组边转超图，二部图看法')
plt.tight_layout()
plt.show()
