# encoding: utf-8
"""Rulkov 离散映射节点，二变量。

模型
----
    x_{k+1} = alpha/(1 + x_k^2) + y_k + I_ext + I_cpl_x
    y_{k+1} = y_k - sigma*x_k - beta + I_cpl_y

x 是快变量，对应膜电位，y 是慢变量。
这是迭代映射，不是连续时间微分方程，时间推进靠 k 到 k+1 的映射，
所以不能交给 solve_ivp，要用 algorithms.discrete 或手写循环。

状态布局
--------
    N_vars = 2，y 的长度为 2N
    y[:n_node]   x
    y[n_node:]   y

参数个数
--------
    4 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'Rulkov_model': {
        'name': 'Rulkov',
        'n_state': 2,
        'state': ['x', 'y'],
        'params': {'alpha': 4.3, 'beta': 0.001, 'sigma': 0.001, 'I_ext': 0.0},
        'y0': [0.0, 0.0],
        'method': 'discrete',
    },
}

@njit(cache=True)
def Rulkov_model(t, y, I_cpl=(0., 0.), alpha=4.3, beta=0.001, sigma=0.001, I_ext=0.):
    """Rulkov 映射的一步更新。

    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时刻。映射本身不含 t，保留该参数只为接口一致。
    y : ndarray, shape (2N,)
        展平状态，前 n_node 个是 x，后 n_node 个是 y。
    I_cpl : tuple 或 ndarray
        外部耦合电流，两个分量依次对应 x、y。
    alpha : float
        快变量的非线性增益，默认 4.3，alpha 越大越容易产生尖峰。
    beta : float
        慢变量的漂移系数，默认 0.001。
    sigma : float
        慢变量对快变量的耦合强度，默认 0.001。
    I_ext : float
        恒定外部激励，默认 0.0。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 discrete(Rulkov_model, t, y, 1.) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    参数保持默认，落在静息不动点附近。
    单节点初值，顺序是 (x, y)：
        y0 = np.array([0., 0.])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([0., 0.]), np.ones(n_node)).ravel()
    这组值下 x 在 -0.83 到 -0.38 之间小幅波动，不爆发。
    要爆发行为，把 alpha 调大，或让 sigma、I_ext 非零。
    该模型是映射，每步要用 discrete，不能交给 solve_ivp。

    返回
    ----
    ndarray, shape (2N,)
        下一时刻的状态，不是导数。调用方要把返回值覆盖到当前状态。
    """
    n = y.size // 2
    x = y[:n]
    yy = y[n:]

    res = np.zeros_like(y)

    # x_{k+1} = alpha/(1 + x_k^2) + y_k + I_ext + 耦合电流
    res[:n] = alpha / (1 + x**2) + yy + I_ext + I_cpl[0]

    # y_{k+1} = y_k - sigma*x_k - beta + 耦合电流
    res[n:] = yy - sigma * x - beta + I_cpl[1]

    return res
