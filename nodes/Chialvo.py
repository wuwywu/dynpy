# encoding: utf-8
"""Chialvo 离散映射节点，二变量神经元模型。

模型
----
    x_{k+1} = x_k^2 * exp(y_k - x_k) + k + I_cpl_x
    y_{k+1} = a*y_k - b*x_k + c + I_cpl_y

x 是快变量，对应膜电位的激活量，y 是慢变量，对应恢复或适应过程。
这是迭代映射，不是连续时间微分方程，时间推进靠 k 到 k+1 的映射，
所以不能交给 solve_ivp，要用 algorithms.discrete 或手写循环。

状态布局
--------
    N_vars = 2，y 的长度为 2N
    y[:n_node]  对应 x
    y[n_node:]  对应 y

参数个数
--------
    4 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'Chialvo_model': {
        'name': 'Chialvo',
        'n_state': 2,
        'state': ['x', 'y'],
        'params': {'a': 0.89, 'b': 0.6, 'c': 0.28, 'k': 0.03},
        'y0': [-1.0, 0.5],
        'method': 'discrete',
    },
}

@njit(cache=True)
def Chialvo_model(t, y, I_cpl=(0., 0.),
                  a=0.89, b=0.6, c=0.28, k=0.03):
    """Chialvo 映射的一步更新。

    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时刻。映射本身不含 t，保留该参数只为接口一致。
    y : ndarray, shape (2N,)
        展平状态，前 n_node 个是 x，后 n_node 个是 y。
    I_cpl : tuple 或 ndarray
        外部耦合量，两个分量依次对应 x、y。
    a : float
        慢变量 y 的保持系数，默认 0.89。
    b : float
        慢变量对快变量的反馈系数，默认 0.6，调小会从周期走向非周期簇发。
    c : float
        慢变量的常数偏移，默认 0.28。
    k : float
        快变量的常数偏置，默认 0.03。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 discrete(Chialvo_model, t, y, 1.) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    单节点初值，顺序是 (x, y)：
        y0 = np.array([-1.0, 0.5])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([-1.0, 0.5]), np.ones(n_node)).ravel()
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

    # x_{k+1} = x^2 * exp(y - x) + k
    res[:n] = x**2 * np.exp(yy - x) + k + I_cpl[0]

    # y_{k+1} = a*y - b*x + c
    res[n:] = a * yy - b * x + c + I_cpl[1]

    return res
