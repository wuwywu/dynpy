# encoding: utf-8
"""Hodgkin-Huxley 节点，四变量生物神经元模型。

模型
----
    C_m*dV/dt = I_ext - I_Na - I_K - I_L + I_cpl_V
    dm/dt     = phi_T*(alpha_m*(1-m) - beta_m*m) + I_cpl_m
    dh/dt     = phi_T*(alpha_h*(1-h) - beta_h*h) + I_cpl_h
    dn/dt     = phi_T*(alpha_n*(1-n) - beta_n*n) + I_cpl_n

    I_Na = g_Na*m^3*h*(V - E_Na)
    I_K  = g_K*n^4*(V - E_K)
    I_L  = g_L*(V - E_L)

四个变量分别是膜电位 V、钠通道激活门控 m、钠通道失活门控 h、钾通道门控 n。
门控开闭速率 alpha、beta 都是 V 的函数，温度通过 phi_T 修正。

状态布局
--------
    N_vars = 4，y 的长度为 4N
    y[:n_node]       V
    y[n_node:2N]     m
    y[2N:3N]         h
    y[3N:]           n

参数个数
--------
    9 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'HH_model': {
        'name': 'HH',
        'n_state': 4,
        'state': ['V', 'm', 'h', 'n'],
        'params': {'g_Na': 120.0, 'g_K': 36.0, 'g_L': 0.3, 'E_Na': 50.0, 'E_K': -77.0, 'E_L': -54.4, 'C_m': 1.0, 'I_ext': 10.0, 'temperature': 6.3},
        'y0': [-65.0, 0.6, 0.4, 0.4],
        'method': 'RK45',
    },
}

@njit(cache=True)
def HH_model(t, y, I_cpl=(0., 0., 0., 0.),
             g_Na=120., g_K=36., g_L=0.3, E_Na=50., E_K=-77., E_L=-54.4,
             C_m=1., I_ext=10., temperature=6.3):
    """HH 节点在某一时刻的导数。

    签名满足 fun(t, y, *args) 约定，可直接交给 solve_ivp 或定步长算法。
    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。模型自治，导数不显含 t。
    y : ndarray, shape (4N,)
        展平状态，依次是 V、m、h、n 四段，每段长度 n_node。
    I_cpl : tuple 或 ndarray
        外部耦合电流，四分量依次对应 V、m、h、n。
    g_Na : float
        钠通道最大电导，默认 120。
    g_K : float
        钾通道最大电导，默认 36。
    g_L : float
        漏电流电导，默认 0.3。
    E_Na : float
        钠通道反转电位，默认 50。
    E_K : float
        钾通道反转电位，默认 -77。
    E_L : float
        漏电流反转电位，默认 -54.4。
    C_m : float
        膜电容，默认 1。C_m 越大，膜电位变化越慢。
    I_ext : float
        恒定外部激励电流，默认 10。
    temperature : float
        摄氏温度，用于门控速率的温度修正，默认 6.3。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(HH_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    参数保持默认，I_ext=10 时处于规则放电。
    单节点初值，顺序是 (V, m, h, n)：
        y0 = np.array([-65., 0.6, 0.4, 0.4])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([-65., 0.6, 0.4, 0.4]), np.ones(n_node)).ravel()
    这组值下 V 在约 [-75, 40] 之间放电，m 冲到 1，h 掉到 0.07 左右。
    想让节点静息，把 I_ext 降到 0 附近即可。

    返回
    ----
    ndarray, shape (4N,)
        导数，依次是 dV/dt、dm/dt、dh/dt、dn/dt 四段。
    """
    nv = y.size // 4
    V = y[:nv]
    m = y[nv:2 * nv]
    h = y[2 * nv:3 * nv]
    nn = y[3 * nv:]

    # 防止 alpha 公式在 V = -55 附近出现 0/0
    epsilon = 1e-12

    # 钾通道门控的开、闭速率
    alpha_n = 0.01 * (V + 55) / (1 - np.exp(-(V + 55) / 10) + epsilon)
    beta_n = 0.125 * np.exp(-(V + 65) / 80)

    # 钠通道激活门控的开、闭速率
    alpha_m = 0.1 * (V + 40) / (1 - np.exp(-(V + 40) / 10) + epsilon)
    beta_m = 4 * np.exp(-(V + 65) / 18)

    # 钠通道失活门控的开、闭速率
    alpha_h = 0.07 * np.exp(-(V + 65) / 20)
    beta_h = 1 / (1 + np.exp(-(V + 35) / 10))

    # 三个门控变量的导数，先按基准温度计算
    dm = alpha_m * (1 - m) - beta_m * m + I_cpl[1]
    dh = alpha_h * (1 - h) - beta_h * h + I_cpl[2]
    dn = alpha_n * (1 - nn) - beta_n * nn + I_cpl[3]

    # 温度修正因子，Q10 = 3
    phi = 3.0 ** ((temperature - 6.3) / 10)
    dm *= phi
    dn *= phi
    dh *= phi

    # 三类离子电流
    I_Na = g_Na * m**3 * h * (V - E_Na)
    I_K = g_K * nn**4 * (V - E_K)
    I_L = g_L * (V - E_L)

    # 膜电位导数，由膜电容上的充放电平衡决定
    dV = (I_ext - I_Na - I_K - I_L + I_cpl[0]) / C_m

    res = np.zeros_like(y)
    res[:nv] = dV
    res[nv:2 * nv] = dm
    res[2 * nv:3 * nv] = dh
    res[3 * nv:] = dn

    return res
