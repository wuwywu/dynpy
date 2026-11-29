# encoding: utf-8
"""connect 全功能测试：直接调用每个公开函数，不写辅助函数。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

n_node = 8

print('========== builders 建立网络 ==========')
pre_ids, post_ids, weights = dp.random_graph(n_node, probability=0.3, seed=1)
print('random_graph 边表行数', pre_ids.size)
print('random_graph 稠密矩阵', dp.random_graph(n_node, probability=0.3, seed=1,
                                          dense=True).shape)
dpre, dpost, dweights = dp.connect.directed_random_graph(n_node, probability=0.3,
                                                          seed=1)
print('directed_random_graph 行数', dpre.size)
sf_pre, sf_post, sf_w = dp.scale_free(n_node, n_init=3, n_add=1, seed=1)
print('scale_free 行数', sf_pre.size)
sw_pre, sw_post, sw_w = dp.small_world(n_node, k=4, probability=0.2, seed=1)
print('small_world 行数', sw_pre.size)
dsw_pre, dsw_post, dsw_w = dp.connect.directed_small_world(
    n_node, k=2, probability=0.2, seed=1)
print('directed_small_world 行数', dsw_pre.size)
rl_pre, rl_post, rl_w = dp.ring_lattice(n_node, k=4)
print('ring_lattice 行数', rl_pre.size)
drl_pre, drl_post, drl_w = dp.connect.directed_ring_lattice(n_node, k=2)
print('directed_ring_lattice 行数', drl_pre.size)
g_pre, g_post, g_w = dp.grid_2d(3, 3)
print('grid_2d 行数', g_pre.size)
b_pre, b_post, b_w = dp.binary_random(4, 4, probability=0.4, seed=1)
print('binary_random 行数', b_pre.size)
rw_pre, rw_post, rw_w = dp.rewire(pre_ids, post_ids, weights, n_node,
                                   eta=0.2, seed=1)
print('rewire 行数', rw_pre.size)
ml, mpre, mpost, mw = dp.multiplex_network(n_node, 3,
                                           probability=[0.2, 0.3, 0.4], seed=1)
print('multiplex 行数', ml.size, '稠密张量',
      dp.multiplex_network(n_node, 3, probability=[0.2, 0.3, 0.4], seed=1,
                           dense=True).shape)

print('========== builders njit 函数直接调用 ==========')
print('random_graph_edges', dp.connect.random_graph_edges(
    n_node, 0.3, None, 1)[0].size,
      'random_graph_matrix', dp.connect.random_graph_matrix(
          n_node, 0.3, None, 1).shape)
print('directed_random_graph_edges', dp.connect.directed_random_graph_edges(
    n_node, 0.3, None, 1)[0].size,
      'directed_random_graph_matrix', dp.connect.directed_random_graph_matrix(
          n_node, 0.3, None, 1).shape)
print('scale_free_edges', dp.connect.scale_free_edges(
    n_node, 3, 1, 1)[0].size,
      'scale_free_matrix', dp.connect.scale_free_matrix(
          n_node, 3, 1, 1).shape)
print('small_world_edges', dp.connect.small_world_edges(
    n_node, 4, 0.2, 1)[0].size,
      'small_world_matrix', dp.connect.small_world_matrix(
          n_node, 4, 0.2, 1).shape)
print('directed_small_world_edges', dp.connect.directed_small_world_edges(
    n_node, 2, 0.2, 1)[0].size,
      'directed_small_world_matrix', dp.connect.directed_small_world_matrix(
          n_node, 2, 0.2, 1).shape)
print('ring_lattice_edges', dp.connect.ring_lattice_edges(n_node, 4)[0].size,
      'ring_lattice_matrix', dp.connect.ring_lattice_matrix(n_node, 4).shape)
print('directed_ring_lattice_edges', dp.connect.directed_ring_lattice_edges(
    n_node, 2)[0].size,
      'directed_ring_lattice_matrix', dp.connect.directed_ring_lattice_matrix(
          n_node, 2).shape)
print('grid_2d_edges', dp.connect.grid_2d_edges(3, 3)[0].size,
      'grid_2d_matrix', dp.connect.grid_2d_matrix(3, 3).shape)
print('binary_random_edges', dp.connect.binary_random_edges(
    4, 4, 0.4, 1)[0].size,
      'binary_random_matrix', dp.connect.binary_random_matrix(
          4, 4, 0.4, 1).shape)
print('rewire_edges', dp.connect.rewire_edges(
    pre_ids, post_ids, weights, n_node, 0.2, 1)[0].size,
      'rewire_matrix', dp.connect.rewire_matrix(
          pre_ids, post_ids, weights, n_node, 0.2, 1).shape)
mp = np.array([0.2, 0.3, 0.4])
print('multiplex_edges', dp.connect.multiplex_edges(
    n_node, 3, mp, 1, False)[0].size,
      'multiplex_matrix', dp.connect.multiplex_matrix(
          n_node, 3, mp, 1, False).shape)

adj = dp.random_graph(n_node, probability=0.5, seed=2, dense=True)
all_edges = dp.higher_edges(adj)
print('higher_edges 各阶', {o: a.shape[0] for o, a in all_edges.items()})
print('next_order_edges', dp.next_order_edges(adj).shape)

print('========== tools 转换与分析 ==========')
A = dp.to_dense(pre_ids, post_ids, weights, n_node)
print('to_dense', A.shape)
sp_pre, sp_post, sp_w = dp.to_edge_list(A)
print('to_edge_list 行数', sp_pre.size)
print('summary', dp.summary(pre_ids, post_ids, n_node))

import networkx as nx
G = nx.karate_club_graph()
fn_pre, fn_post, fn_w, fn_names = dp.from_networkx(G)
print('from_networkx 行数', fn_pre.size)
tn_G = dp.to_networkx(pre_ids, post_ids, weights, n_node)
print('to_networkx 节点', tn_G.number_of_nodes())

S = dp.to_xgi(all_edges)
print('to_xgi 复形边数', S.num_edges)
H = dp.to_xgi(all_edges, simplicial=False)
print('to_xgi 超图边数', H.num_edges)
oe_pre, oe_post = dp.order_edge_ids(all_edges, 2)
print('order_edge_ids 二阶 pre', oe_pre.shape, 'post', oe_post.shape)
tensor = dp.edges_tensor(n_node, all_edges[2])
print('edges_tensor 二阶', tensor.shape)

print('network_properties 字段数', len(dp.network_properties(G)))
print('hypergraph_properties 字段数', len(dp.hypergraph_properties(H)))
print('laplacian', dp.laplacian(pre_ids, post_ids, weights, n_node).shape)
print('networkx_laplacian', dp.networkx_laplacian(G).shape)
L_t, Ki, Kij = dp.laplacian_from_tensor(tensor)
print('laplacian_from_tensor', L_t.shape)
A_h, D_h, L_h = dp.laplacian_from_hyperedges(n_node, all_edges[2])
print('laplacian_from_hyperedges', L_h.shape)
print('xgi_laplacian', dp.xgi_laplacian(H, order=1).shape)
print('xgi_multiorder_laplacian',
      dp.xgi_multiorder_laplacian(H, [1, 2], [0.5, 0.5]).shape)
print('xgi_normalized_laplacian',
      dp.xgi_normalized_laplacian(H).shape)

dp.draw_network(G)
dp.draw_hypergraph(H)
dp.draw_hypergraph_bipartite(H)
plt.close('all')
print('三个画图函数调用完成')

print('========== datasets 读取 ==========')
print('available_datasets 数量', len(dp.available_datasets()))
print('load_dataset networkx', type(dp.load_dataset('karate_club')).__name__)
print('load_dataset mtx', type(dp.load_dataset('celegansneural')).__name__)
mtx_path = os.path.join(dp.connect.datasets.real_data_dir(),
                        'celegansneural.mtx')
print('load_from_path', type(dp.load_from_path(mtx_path)).__name__)
print('load_from_path dense',
      type(dp.load_from_path(mtx_path, dense=True)).__name__)
print('available_xgi_datasets', dp.connect.datasets.available_xgi_datasets())
