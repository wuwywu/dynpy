# encoding: utf-8
"""画图示例：用 networkx 画普通网络，用 xgi 画高阶超图与二部图。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import matplotlib.pyplot as plt
import xgi
import dynpy as dp

dp.plotting.setup_plot_fonts()

fig, ax = plt.subplots(2, 2, figsize=(11, 9.5))

# 普通网络：networkx 画，节点按度着色，小图自动显示标签
G1 = dp.load_dataset('karate_club')
dp.draw_network(G1, ax=ax[0, 0])
ax[0, 0].set_title('networkx：karate_club')

G2 = dp.load_dataset('les_miserables')
dp.draw_network(G2, ax=ax[0, 1], with_labels=False)
ax[0, 1].set_title('networkx：les_miserables')

# 高阶网络：构造一个 xgi 超图，演示两种画法
H = xgi.Hypergraph([[0, 1, 2], [2, 3], [1, 3, 4], [0, 4], [0, 1, 4]])

dp.draw_hypergraph(H, ax=ax[1, 0], node_labels=True,
                   hyperedge_labels=True, hull=True)
ax[1, 0].set_title('xgi：超图画法')

dp.draw_hypergraph_bipartite(H, ax=ax[1, 1], node_labels=True)
ax[1, 1].set_title('xgi：二部画法')

plt.tight_layout()
plt.show()
