# encoding: utf-8
"""Morris-Lecar 节点，二变量可放电振子。

模型
----
    dv/dt = (I_ext - gL*(v-EL) - gK*w*(v-EK) - gCa*m_inf*(v-ECa) + I_cpl_v)/Cm
    dw/dt = phi*(w_inf - w)/tau_w + I_cpl_w

v 是膜电位，w 是恢复变量。m_inf、w_inf、tau_w 都由 v 算出，
其中 m_inf 是瞬时激活的钙通道，不参与积分。
该模型常用于研究 Type II 兴奋性与簇放电。

状态布局
--------
    N_vars = 2，y 的长度为 2N
    y[:n_node]   v
    y[n_node:]   w

参数个数
--------
    13 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'ML_model': {
        'name': 'ML',
        'n_state': 2,
        'state': ['v', 'w'],
        'params': {'gK': 8.0, 'gL': 2.0, 'gCa': 4.4, 'EK': -84.0, 'EL': -60.0, 'ECa': 120.0, 'Cm': 20.0, 'V1': -1.2, 'V2': 18.0, 'V3': 2.0, 'V4': 30.0, 'phi': 0.04, 'I_ext': 100.0},
        'y0': [-60.0, 0.1],
        'method': 'RK45',
    },
}

@njit(cache=True)
def ML_model(t, y, I_cpl=(0., 0.),
             gK=8., gL=2., gCa=4.4, EK=-84., EL=-60., ECa=120., Cm=20.,
             V1=-1.2, V2=18., V3=2., V4=30., phi=0.04, I_ext=100.):
    """ML 节点在某一时刻的导数。

    签名满足 fun(t, y, *args) 约定，可直接交给 solve_ivp 或定步长算法。
    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。模型自治，导数不显含 t。
    y : ndarray, shape (2N,)
        展平状态，前 n_node 个是 v，后 n_node 个是 w。
    I_cpl : tuple 或 ndarray
        外部耦合电流，两个分量依次对应 v、w。
    gK : float
        钾通道电导，默认 8。
    gL : float
        漏电流电导，默认 2。
    gCa : float
        钙通道电导，默认 4.4。
    EK : float
        钾通道反转电位，默认 -84。
    EL : float
        漏电流反转电位，默认 -60。
    ECa : float
        钙通道反转电位，默认 120。
    Cm : float
        膜电容，默认 20。
    V1 : float
        钙通道激活曲线的半激活电位，默认 -1.2。
    V2 : float
        钙通道激活曲线的斜率，默认 18。
    V3 : float
        钾通道恢复曲线的半激活电位，默认 2。
    V4 : float
        钾通道恢复曲线的斜率，默认 30。
    phi : float
        恢复变量的时间尺度，默认 0.04。
    I_ext : float
        恒定外部激励电流，默认 100。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(ML_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    参数保持默认，I_ext=100 时处于规则放电。
    单节点初值，顺序是 (v, w)：
        y0 = np.array([-60., 0.1])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([-60., 0.1]), np.ones(n_node)).ravel()
    这组值下 v 在约 [-60, 37] 之间放电，w 在 0.08 到 0.5 之间起伏。
    想让节点静息，把 I_ext 降到 0 附近。

    返回
    ----
    ndarray, shape (2N,)
        导数，前 n_node 个是 dv/dt，后 n_node 个是 dw/dt。
    """
    n = y.size // 2
    v = y[:n]
    w = y[n:]

    # 钙通道瞬时激活曲线
    m_inf = 0.5 * (1. + np.tanh((v - V1) / V2))

    # 钾通道恢复曲线的稳态值与时间常数
    w_inf = 0.5 * (1. + np.tanh((v - V3) / V4))
    tau_w = 1. / np.cosh((v - V3) / (2 * V4))

    res = np.zeros_like(y)

    # dv/dt = (I_ext - gL*(v-EL) - gK*w*(v-EK) - gCa*m_inf*(v-ECa) + 耦合电流)/Cm
    res[:n] = (I_ext - gL * (v - EL) - gK * w * (v - EK)
               - gCa * m_inf * (v - ECa) + I_cpl[0]) / Cm

    # dw/dt = phi*(w_inf - w)/tau_w + 耦合电流
    res[n:] = phi * (w_inf - w) / tau_w + I_cpl[1]

    return res
