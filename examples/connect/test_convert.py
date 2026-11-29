# encoding: utf-8
"""稀疏与稠密互转示例：同一张图两种表示必须等价，带权边要能叠起来"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import dynpy as dp

n_node = 60

# 边表产，dense 参数产矩阵，两者应该给出同一张图
pre_ids, post_ids, weights = dp.small_world(n_node, k=6, probability=0.2, seed=1)
A_sparse = dp.to_dense(pre_ids, post_ids, weights, n_node)
A_dense = dp.small_world(n_node, k=6, probability=0.2,seed=1, dense=True)
print('同一张图', np.array_equal(A_sparse, A_dense))

# 稠密拆回边表，再转回去，应该还是原矩阵
pre2, post2, w2 = dp.to_edge_list(A_dense)
back = dp.to_dense(pre2, post2, w2, n_node, True)
print('往返一致', np.array_equal(back, A_dense), '拆出边数', pre2.size)

# 带权：同一对节点两条边，转矩阵时权重叠加
pre_ids = np.array([0, 1, 0])
post_ids = np.array([1, 0, 1])
weights = np.array([2.0, 3.0, 1.5])
A = dp.to_dense(pre_ids, post_ids, weights, 3, True)
print('叠加权重\n', A)
print('0->1 共', A[0, 1])

# 阈值：绝对值很小的权重可以按 tol 过滤掉，避免矩阵里全是浮点噪声
A2 = A.copy()
A2[0, 1] = 1e-12
pre3, post3, w3 = dp.to_edge_list(A2, tol=1e-9)
print('按 tol 过滤后', pre3.size, '条边')
