# encoding: utf-8
"""二维晶格扩散耦合，5 点与 9 点差分。

模型
----
节点排成 nx x ny 的网格，每个点只和自己的上下左右（4 邻接）
或再加四个对角（8 邻接）交换。离散拉普拉斯：

    4 邻接：I = D * (上 + 下 + 左 + 右 - 4 x)
    8 邻接：I = D * (上 + 下 + 左 + 右 + 左上 + 右上 + 左下 + 右下 - 8 x)

这套写法本身就是稀疏的：每个点只碰邻居，总代价 O(n_node)，
不构造 n_node x n_node 矩阵，也不建边表。边界用平移实现：

    No_flow  越界位置取边界自身的值，导数为零，等价 Neumann 边界
    periodic 越界位置绕回另一端，等价周期边界

这是 1.0 couples/diffusion2D.py 的四个内核，签名改成与节点一致的
时间在前、参数收尾，输入输出都走一维数组。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'diffusion_2d',
    'params': {'D': 0.5},
    'sparse': ['5 点差分（4 邻接）', '9 点差分（8 邻接）'],
    'returns': '长度 nx*ny 的耦合电流（只含这一个分量）',
    'init': {},
    'init_note': '无状态，不需要初值。x 传展平后的网格状态。',
}


@njit(cache=True)
def diffusion_2d_no_flow4(t, x, nx, ny, D=0.5):
    """无流边界的 4 邻接扩散，5 点差分。

    参数
    ----
    t : float
        当前时间，扩散不显含时间，保留以对齐节点内核的调用顺序。
    x : ndarray, shape (nx * ny,)
        网格上各点的状态分量，按行优先展平，即 x[i * ny + j] 对应 (i, j)。
    nx, ny : int
        网格的行数与列数。
    D : float, 默认 0.5
        扩散系数。节点数越多、点间距越小，同一个 D 的效果越强，
        网格尺寸变化时要同步调小。

    取值方式
    --------
    参数名和 INFO 里 params 字典的键、默认值完全一致：

        D = dp.couples.diffusion_2d.INFO['params']['D']
        I = dp.diffusion_2d_no_flow4(t, x, nx, ny, D)

    也可以省略 D，用签名里的默认值 0.5。

    返回
    --------
    ndarray, shape (nx * ny,)
        展平的耦合电流，顺序与 x 一致。

    注意
    --------
    无流边界下角点和边点实际邻居少于四个，差分项自动变小，
    这不是 bug，是 Neumann 边界的自然结果。
    """
    v = x.reshape((nx, ny))

    up = np.vstack((v[0:1, :], v[:-1, :]))
    down = np.vstack((v[1:, :], v[-1:, :]))
    left = np.hstack((v[:, 0:1], v[:, :-1]))
    right = np.hstack((v[:, 1:], v[:, -1:]))

    return (D * (up + down + left + right - 4. * v)).ravel()


@njit(cache=True)
def diffusion_2d_no_flow8(t, x, nx, ny, D=0.5):
    """无流边界的 8 邻接扩散，9 点差分。

    参数
    ----
    t : float
        当前时间。
    x : ndarray, shape (nx * ny,)
        按行优先展平的网格状态。
    nx, ny : int
        网格的行数与列数。
    D : float, 默认 0.5
        扩散系数。8 邻接比 4 邻接多四个对角项，同样 D 下耦合更强，
        从 4 邻接换过来时要把 D 调小。

    取值方式
    --------
    参数名和 INFO 里 params 字典的键、默认值完全一致：

        D = dp.couples.diffusion_2d.INFO['params']['D']
        I = dp.diffusion_2d_no_flow8(t, x, nx, ny, D)

    也可以省略 D，用签名里的默认值 0.5。

    返回
    --------
    ndarray, shape (nx * ny,)
        展平的耦合电流。

    注意
    --------
    8 邻接的差分系数是 8，不是 4，换成 4 会让整体偏置。
    """
    v = x.reshape((nx, ny))

    up = np.vstack((v[0:1, :], v[:-1, :]))
    down = np.vstack((v[1:, :], v[-1:, :]))
    left = np.hstack((v[:, 0:1], v[:, :-1]))
    right = np.hstack((v[:, 1:], v[:, -1:]))

    up_left = np.vstack((left[0:1, :], left[:-1, :]))
    up_right = np.vstack((right[0:1, :], right[:-1, :]))
    down_left = np.vstack((left[1:, :], left[-1:, :]))
    down_right = np.vstack((right[1:, :], right[-1:, :]))

    return (D * (up + down + left + right
                 + up_left + up_right + down_left + down_right
                 - 8. * v)).ravel()


@njit(cache=True)
def diffusion_2d_periodic4(t, x, nx, ny, D=0.5):
    """周期边界的 4 邻接扩散，5 点差分。

    参数
    ----
    t : float
        当前时间。
    x : ndarray, shape (nx * ny,)
        按行优先展平的网格状态。
    nx, ny : int
        网格的行数与列数。
    D : float, 默认 0.5
        扩散系数。周期边界下每个点都恰好有四个邻居，
        比无流边界耦合均匀，同样的 D 更快出现空间同步。

    取值方式
    --------
    参数名和 INFO 里 params 字典的键、默认值完全一致：

        D = dp.couples.diffusion_2d.INFO['params']['D']
        I = dp.diffusion_2d_periodic4(t, x, nx, ny, D)

    也可以省略 D，用签名里的默认值 0.5。

    返回
    --------
    ndarray, shape (nx * ny,)
        展平的耦合电流。

    注意
    --------
    周期边界在 nx 或 ny 小于 3 时会重复计入同一个邻居，实际很少这么用。
    """
    v = x.reshape((nx, ny))

    up = np.vstack((v[-1:, :], v[:-1, :]))
    down = np.vstack((v[1:, :], v[:1, :]))
    left = np.hstack((v[:, -1:], v[:, :-1]))
    right = np.hstack((v[:, 1:], v[:, :1]))

    return (D * (up + down + left + right - 4. * v)).ravel()


@njit(cache=True)
def diffusion_2d_periodic8(t, x, nx, ny, D=0.5):
    """周期边界的 8 邻接扩散，9 点差分。

    参数
    ----
    t : float
        当前时间。
    x : ndarray, shape (nx * ny,)
        按行优先展平的网格状态。
    nx, ny : int
        网格的行数与列数。
    D : float, 默认 0.5
        扩散系数。八个邻居都计入，是四种组合里耦合最强的一种。

    取值方式
    --------
    参数名和 INFO 里 params 字典的键、默认值完全一致：

        D = dp.couples.diffusion_2d.INFO['params']['D']
        I = dp.diffusion_2d_periodic8(t, x, nx, ny, D)

    也可以省略 D，用签名里的默认值 0.5。

    返回
    --------
    ndarray, shape (nx * ny,)
        展平的耦合电流。
    """
    v = x.reshape((nx, ny))

    up = np.vstack((v[-1:, :], v[:-1, :]))
    down = np.vstack((v[1:, :], v[:1, :]))
    left = np.hstack((v[:, -1:], v[:, :-1]))
    right = np.hstack((v[:, 1:], v[:, :1]))

    up_left = np.vstack((left[-1:, :], left[:-1, :]))
    up_right = np.vstack((right[-1:, :], right[:-1, :]))
    down_left = np.vstack((left[1:, :], left[:1, :]))
    down_right = np.vstack((right[1:, :], right[:1, :]))

    return (D * (up + down + left + right
                 + up_left + up_right + down_left + down_right
                 - 8. * v)).ravel()
