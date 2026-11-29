# encoding: utf-8
"""Lorenz 混沌系统，三变量。

模型
----
    dx/dt = sigma*(y - x) + I_cpl_x
    dy/dt = x*(rho - z) - y + I_cpl_y
    dz/dt = x*y - beta*z + I_cpl_z

这是经典的连续混沌系统，用来做蝴蝶形吸引子、同步与网络重构研究。
该模型不产生神经元放电，三个变量没有生理含义。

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
    'Lorenz_model': {
        'name': 'Lorenz',
        'n_state': 3,
        'state': ['x', 'y', 'z'],
        'params': {'sigma': 10.0, 'rho': 28.0, 'beta': 2.6666666666666665},
        'y0': [1.0, 1.0, 1.0],
        'method': 'RK45',
    },
}

@njit(cache=True)
def Lorenz_model(t, y, I_cpl=(0., 0., 0.), sigma=10., rho=28., beta=8. / 3.):
    """Lorenz 节点在某一时刻的导数。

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
    sigma : float
        Prandtl 数，控制 y 到 x 的拉伸与 x 自身的耗散，默认 10。
    rho : float
        Rayleigh 数，控制对流的强弱，取 28 时进入混沌，默认 28。
    beta : float
        几何因子，控制 z 的耗散，默认 8/3。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(Lorenz_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    参数保持默认，处于经典混沌。
    单节点初值，顺序是 (x, y, z)：
        y0 = np.array([1., 1., 1.])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([1., 1., 1.]), np.ones(n_node)).ravel()
    这组值下 x 在约 [-18, 20]、y 在约 [-24, 27]、z 在约 [1, 48] 之间游走。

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

    # dx/dt = sigma*(y - x) + 耦合电流
    res[:n] = sigma * (yy - x) + I_cpl[0]

    # dy/dt = x*(rho - z) - y + 耦合电流
    res[n:2 * n] = x * (rho - z) - yy + I_cpl[1]

    # dz/dt = x*y - beta*z + 耦合电流
    res[2 * n:] = x * yy - beta * z + I_cpl[2]

    return res
