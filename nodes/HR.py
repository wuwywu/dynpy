# encoding: utf-8
"""Hindmarsh-Rose 节点，三变量可放电振子。

模型
----
    dx/dt = y - a*x^3 + b*x^2 - z + I_ext + I_cpl_x
    dy/dt = c - d*x^2 - y + I_cpl_y
    dz/dt = r*(s*(x - xR) - z) + I_cpl_z

x 是膜电位，y 是快速恢复变量，z 是慢适应变量。
三变量结构可以刻画 bursting，也就是簇放电。

状态布局
--------
    N_vars = 3，y 的长度为 3N
    y[:n_node]     x
    y[n_node:2N]   y
    y[2N:]         z

参数个数
--------
    8 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'HR_model': {
        'name': 'HR',
        'n_state': 3,
        'state': ['x', 'y', 'z'],
        'params': {'a': 1.0, 'b': 3.0, 'c': 1.0, 'd': 5.0, 'r': 0.006, 's': 4.0, 'xR': -1.6, 'I_ext': 3.2},
        'y0': [0.1, 0.1, 0.1],
        'method': 'RK45',
    },
}

@njit(cache=True)
def HR_model(t, y, I_cpl=(0., 0., 0.),
             a=1., b=3., c=1., d=5., r=0.006, s=4., xR=-1.6, I_ext=3.2):
    """HR 节点在某一时刻的导数。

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
    a : float
        x 的三次项系数，默认 1，决定放电波形的非线性程度。
    b : float
        x 的二次项系数，默认 3。
    c : float
        y 方程的常数激励项，默认 1。
    d : float
        y 对 x 的增益，默认 5。
    r : float
        慢适应变量 z 的时间尺度，默认 0.006，r 越小 z 越慢。
    s : float
        慢适应对 x 的耦合强度，默认 4。
    xR : float
        静息电位参考值，默认 -1.6。
    I_ext : float
        恒定外部激励电流，默认 3.2。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(HR_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    参数保持默认，处于混沌放电。
    单节点初值，顺序是 (x, y, z)：
        y0 = np.array([0.1, 0.1, 0.1])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([0.1, 0.1, 0.1]), np.ones(n_node)).ravel()
    这组值下 x 在约 [-1.0, 2.4] 之间尖峰放电，y 会低到 -11 附近。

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

    # dx/dt = y - a*x^3 + b*x^2 - z + I_ext + 耦合电流
    res[:n] = yy - a * x**3 + b * x**2 - z + I_ext + I_cpl[0]

    # dy/dt = c - d*x^2 - y + 耦合电流
    res[n:2 * n] = c - d * x**2 - yy + I_cpl[1]

    # dz/dt = r*(s*(x - xR) - z) + 耦合电流
    res[2 * n:] = r * (s * (x - xR) - z) + I_cpl[2]

    return res
