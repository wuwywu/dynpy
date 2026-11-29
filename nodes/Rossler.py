# encoding: utf-8
"""Rossler 混沌系统，三变量。

模型
----
    dx/dt = -y - z + I_cpl_x
    dy/dt = x + alpha*y + I_cpl_y
    dz/dt = beta + z*(x - gamma) + I_cpl_z

这是比 Lorenz 更简单的连续混沌系统，只有一个非线性项 z*x。
相空间里是一条折叠的环带，常用来做同步与保密通信研究。
该模型不产生神经元放电。

状态布局
--------
    N_vars = 3，y 的长度为 3N
    y[:n_node]     x
    y[n_node:2N]   y
    y[2N:]    z

参数个数
--------
    3 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'Rossler_model': {
        'name': 'Rossler',
        'n_state': 3,
        'state': ['x', 'y', 'z'],
        'params': {'alpha': 0.2, 'beta': 0.2, 'gamma': 9.0},
        'y0': [1.0, 1.0, 1.0],
        'method': 'RK45',
    },
}

@njit(cache=True)
def Rossler_model(t, y, I_cpl=(0., 0., 0.), alpha=0.2, beta=0.2, gamma=9.):
    """Rossler 节点在某一时刻的导数。

    签名满足 fun(t, y, *args) 约定，可直接交给 solve_ivp 或定步长算法。
    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。模型自治，导数不显含 t。
    y : ndarray, shape (3N,)
        展平状态，依次是 x、y、z 三段，每段长度 n_node。
    I_cpl : tuple 或 ndarray
        外部耦合电流，三分量依次对应 x、y、z。
    alpha : float
        x 到 y 的耦合强度，控制相空间里的旋转，默认 0.2。
    beta : float
        z 方程的常数项，默认 0.2。
    gamma : float
        z 方程中 x 的阈值，控制折叠幅度，默认 9.0。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(Rossler_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    参数保持默认，处于混沌。
    单节点初值，顺序是 (x, y, z)：
        y0 = np.array([1., 1., 1.])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([1., 1., 1.]), np.ones(n_node)).ravel()
    这组值下 x 在约 [-14, 17]、y 在约 [-17, 12]、z 在约 [0, 50] 之间旋转。

    返回
    ----
    ndarray, shape (3N,)
        导数，依次是 dx/dt、dy/dt、dz/dt 三段。
    """
    n = y.size // 3
    x = y[:n]
    yy = y[n:2 * n]
    z = y[2 * n:]

    res = np.zeros_like(y)

    # dx/dt = -y - z + 耦合电流
    res[:n] = -yy - z + I_cpl[0]

    # dy/dt = x + alpha*y + 耦合电流
    res[n:2 * n] = x + alpha * yy + I_cpl[1]

    # dz/dt = beta + z*(x - gamma) + 耦合电流
    res[2 * n:] = beta + z * (x - gamma) + I_cpl[2]

    return res
