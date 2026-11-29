# encoding: utf-8
"""Hastings-Powell 三营养级生态模型。

模型
----
    dx/dt = x*(1 - x) - f_1*y + I_cpl_x
    dy/dt = f_1*y - f_2*z - d1*y + I_cpl_y
    dz/dt = f_2*z - d2*z + I_cpl_z

    f_1 = a1*x/(1 + b1*x)
    f_2 = a2*y/(1 + b2*y)

x 是资源或猎物，y 是中间捕食者，z 是顶级捕食者。
f 是饱和型功能反应，描述捕食率随猎物密度上升而饱和。
该模型不产生神经元放电，属于生态动力学。

状态布局
--------
    N_vars = 3，y 的长度为 3N
    y[:n_node]     x
    y[n_node:2N]   y
    y[2N:]         z

参数个数
--------
    6 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'HP_model': {
        'name': 'HP',
        'n_state': 3,
        'state': ['x', 'y', 'z'],
        'params': {'a1': 5.0, 'b1': 3.0, 'a2': 0.1, 'b2': 2.0, 'd1': 0.4, 'd2': 0.01},
        'y0': [1.0, 1.0, 1.0],
        'method': 'RK45',
    },
}

@njit(cache=True)
def HP_model(t, y, I_cpl=(0., 0., 0.),
             a1=5., b1=3., a2=0.1, b2=2., d1=0.4, d2=0.01):
    """HP 节点在某一时刻的导数。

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
    a1 : float
        猎物到中间捕食者的最大捕食率，默认 5。
    b1 : float
        该捕食率随猎物密度饱和的系数，默认 3。
    a2 : float
        中间捕食者到顶级捕食者的最大捕食率，默认 0.1。
    b2 : float
        该捕食率随中间捕食者密度饱和的系数，默认 2。
    d1 : float
        中间捕食者的死亡率，默认 0.4。
    d2 : float
        顶级捕食者的死亡率，默认 0.01。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(HP_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    单节点初值，顺序是 (x, y, z)：
        y0 = np.array([1., 1., 1.])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([1., 1., 1.]), np.ones(n_node)).ravel()
    这组值下 x 在 0 到 1 之间、y 在 0 到 1.55 之间、z 在 0.9 到 1.1 之间振荡。
    x 不能取 0 或负数，方程里有 x 的倒数项，会直接把状态打到 NaN。

    返回
    ----
    ndarray, shape (3N,)
        导数，依次是 dx/dt、dy/dt、dz/dt 三段。
    """
    n = y.size // 3
    x = y[:n]
    yy = y[n:2 * n]
    z = y[2 * n:]

    # 饱和型功能反应
    f_1 = a1 * x / (1 + b1 * x)
    f_2 = a2 * yy / (1 + b2 * yy)

    res = np.zeros_like(y)

    # dx/dt = x*(1-x) - f_1*y + 耦合电流
    res[:n] = x * (1 - x) - f_1 * yy + I_cpl[0]

    # dy/dt = f_1*y - f_2*z - d1*y + 耦合电流
    res[n:2 * n] = f_1 * yy - f_2 * z - d1 * yy + I_cpl[1]

    # dz/dt = f_2*z - d2*z + 耦合电流
    res[2 * n:] = f_2 * z - d2 * z + I_cpl[2]

    return res
