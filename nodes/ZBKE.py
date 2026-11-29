# encoding: utf-8
"""ZBKE 非无量纲化模型，二变量。

模型
----
    du/dt = (Iext + I_cpl_u + term2 + term3 + term4)/epsilon1
    dv/dt = 2*(Iext + I_cpl_v) + (1 - v)*w_ss - term2_num/term2_den
    w_ss  = (sqrt(16*gamma*epsilon2*u + v^2 - 2*v + 1) + v - 1)/(4*gamma*epsilon2)
    term2 = (term2_num/term2_den + beta)*(mu - u)/(mu + u)
    term3 = gamma*epsilon2*w_ss^2 + (1 - v)*w_ss
    term4 = -u^2 - u

u 是快变量，v 是慢变量。epsilon1 远大于 epsilon2，
方程刚性很强，solve_ivp 必须用 LSODA 或 Radau，RK45 会出现步长塌陷。

状态布局
--------
    N_vars = 2，y 的长度为 2N
    y[:n_node]   u
    y[n_node:]   v

参数个数
--------
    9 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'ZBKE_model': {
        'name': 'ZBKE',
        'n_state': 2,
        'state': ['u', 'v'],
        'params': {'epsilon1': 0.11, 'epsilon2': 1.7e-05, 'epsilon3': 0.0016, 'alpha': 0.1, 'beta': 1.7e-05, 'gamma': 1.2, 'mu': 0.00024, 'q': 0.9, 'Iext': 0.00011},
        'y0': [0.5, 0.5],
        'method': 'LSODA',
    },
}

@njit(cache=True)
def ZBKE_model(t, y, I_cpl=(0., 0.),
               epsilon1=0.11, epsilon2=1.7e-5, epsilon3=1.6e-3,
               alpha=0.1, beta=1.7e-5, gamma=1.2, mu=2.4e-4, q=0.9, Iext=1.1e-4):
    """ZBKE 节点在某一时刻的导数。

    签名满足 fun(t, y, *args) 约定。该方程刚性，交给 solve_ivp 时建议 LSODA。
    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。模型自治，导数不显含 t。
    y : ndarray, shape (2N,)
        展平状态，前 n_node 个是 u，后 n_node 个是 v。
    I_cpl : tuple 或 ndarray
        外部耦合电流，两个分量依次对应 u、v。
    epsilon1 : float
        快变量的时间尺度，默认 0.11，是刚性的主要来源。
    epsilon2 : float
        慢变量的时间尺度，默认 1.7e-5。
    epsilon3 : float
        v 方程分母中的小量，默认 1.6e-3，影响负微分电阻项的陡峭程度。
    alpha : float
        v 的非线性增益，默认 0.1。
    beta : float
        负微分电阻参数，默认 1.7e-5，控制电流随 v 下降的斜率。
    gamma : float
        稳态电流 w_ss 的系数，默认 1.2。
    mu : float
        u 的边界参数，默认 2.4e-4，决定 u 的取值范围。
    q : float
        v 在负微分电阻项中的增益，默认 0.9。
    Iext : float
        恒定外部激励，默认 1.1e-4。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(ZBKE_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    单节点初值，顺序是 (u, v)：
        y0 = np.array([0.5, 0.5])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([0.5, 0.5]), np.ones(n_node)).ravel()
    这组值下 u 在 0 到 0.84、v 在 0.02 到 0.89 之间演化。
    该方程刚性，solve_ivp 用 LSODA。

    返回
    ----
    ndarray, shape (2N,)
        导数，前 n_node 个是 du/dt，后 n_node 个是 dv/dt。
    """
    n = y.size // 2
    u = y[:n]
    v = y[n:]

    # 稳态 w 的解析解，由二次方程的根给出
    sqrt_term = np.sqrt(16 * gamma * epsilon2 * u + v**2 - 2 * v + 1)
    w_ss = (sqrt_term + v - 1) / (4 * gamma * epsilon2)

    # 负微分电阻项
    term2_numerator = alpha * q * v
    term2_denominator = epsilon3 + 1 - v
    term2 = (term2_numerator / term2_denominator + beta) * (mu - u) / (mu + u)

    # 稳态电流贡献与二次耗散项
    term3 = gamma * epsilon2 * w_ss**2 + (1 - v) * w_ss
    term4 = -u**2 - u

    # du/dt = (Iext + 耦合电流 + term2 + term3 + term4)/epsilon1
    du = (Iext + I_cpl[0] + term2 + term3 + term4) / epsilon1

    # dv/dt = 2*(Iext + 耦合电流) + (1 - v)*w_ss - 负微分电阻项
    dv = 2 * (Iext + I_cpl[1]) + (1 - v) * w_ss - term2_numerator / term2_denominator

    res = np.zeros_like(y)
    res[:n] = du
    res[n:] = dv

    return res
