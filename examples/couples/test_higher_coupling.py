# encoding: utf-8
"""高阶耦合示例：同一组二阶超边上，三种高阶耦合的区别与动力学。

先建高阶网络，再用 order_edge_ids 取二阶稀疏 ID，
然后分别算协同乘积、高阶扩散、协同偏差三种耦合电流，
最后用协同偏差耦合驱动 6 个 FHN 节点。
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

# 第一步：建普通网络，逐阶找高阶边，取二阶
n_node = 6
adj = dp.random_graph(n_node, 0.6, seed=2, dense=True)
all_edges = dp.higher_edges(adj)
print('各阶边数：', {o: a.shape[0] for o, a in all_edges.items()})

# 第二步：order_edge_ids 取二阶，pre_ids 两列、post_ids 一列
pre_ids, post_ids = dp.order_edge_ids(all_edges, 2)
weights = np.ones(post_ids.size)
print('二阶排列行数', post_ids.size, '，pre_ids 形状', pre_ids.shape)

# 第三步：同一组超边、同一状态，看三种耦合电流的区别
x = np.linspace(0.1, 0.6, n_node)
I_syn = dp.higher_synergy_coupling(0., x, pre_ids, post_ids, weights, D=0.5)
I_dif = dp.higher_diffusion_coupling(0., x, pre_ids, post_ids, weights, D=0.5)
I_sim = dp.higher_simplicial_coupling(0., x, pre_ids, post_ids, weights, D=0.5)
print('协同乘积：', np.round(I_syn, 4))
print('高阶扩散：', np.round(I_dif, 4))
print('协同偏差：', np.round(I_sim, 4))

# 第四步：用协同偏差耦合驱动 FHN，耦合只作用在膜电位分量
node = dp.nodes.FHN.INFO['FHN_model']
D = dp.couples.higher_simplicial.INFO['params']['D']
y = np.outer(np.array(node['y0']), np.ones(n_node)).ravel()

dt = 0.05
steps = 2000
series = np.zeros((steps, n_node))
t = 0.
for k in range(steps):
    I = dp.higher_simplicial_coupling(t, y[:n_node], pre_ids, post_ids,
                                      weights, D)
    # FHN 模型参数用签名默认值，只传高阶耦合电流
    y = dp.RK4(dp.FHN_model, t, y, dt, (I, 0.))
    series[k] = y[:n_node]
    t += dt

print('FHN 膜电位范围 %.3f 到 %.3f' % (series.min(), series.max()))

fig, ax = plt.subplots(figsize=(8, 3.5))
for i in range(n_node):
    ax.plot(np.arange(steps) * dt, series[:, i], lw=0.7)
ax.set_xlabel('时间 t')
ax.set_ylabel('膜电位 v')
ax.set_title('6 节点二阶协同偏差耦合，D = %.2f' % D)
fig.tight_layout()
plt.show()
