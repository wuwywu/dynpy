# encoding: utf-8
"""受迫 Duffing 节点，二变量非自治振子。

模型
----
    dx/dt = v
    dv/dt = -damping*v - x^3 + drive_amp*sin(omega*t) + I_cpl_v

x 是位移，v 是速度。恢复力取三次非线性项 -x^3，外加阻尼项和正弦驱动，
驱动项显含时间 t，所以这是非自治系统。定步长积分时 t 由算法逐段传入，
签名仍然满足 fun(t, y, *args) 约定。

状态布局
--------
    N_vars = 2，y 的长度为 2N
    y[:n_node]  对应 x
    y[n_node:]  对应 v

参数个数
--------
    3 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'forced_Duffing_model': {
        'name': 'Duffing',
        'n_state': 2,
        'state': ['x', 'v'],
        'params': {'damping': 0.1, 'drive_amp': 5.6, 'omega': 1.0},
        'y0': [0.1, 0.0],
        'method': 'RK45',
    },
}

@njit(cache=True)
def forced_Duffing_model(t, y, I_cpl=(0., 0.),
                         damping=0.1, drive_amp=5.6, omega=1.0):
    """受迫 Duffing 节点在某一时刻的导数。

    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间，驱动项 sin(omega*t) 显含该量。
    y : ndarray, shape (2N,)
        展平状态，前 n_node 个是位移 x，后 n_node 个是速度 v。
    I_cpl : tuple 或 ndarray
        外部耦合量，两个分量依次对应 x、v。
    damping : float
        线性阻尼系数，默认 0.1。
    drive_amp : float
        正弦驱动的幅值，默认 5.6。
    omega : float
        正弦驱动的角频率，默认 1.0。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(forced_Duffing_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    参数保持默认，系统在周期驱动下进入受迫振荡。
    单节点初值，顺序是 (x, v)：
        y0 = np.array([0.1, 0.0])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([0.1, 0.0]), np.ones(n_node)).ravel()

    返回
    ----
    ndarray, shape (2N,)
        导数，依次是 dx/dt、dv/dt 两段。
    """
    n = y.size // 2
    x = y[:n]
    v = y[n:]

    res = np.zeros_like(y)

    # dx/dt = v
    res[:n] = v + I_cpl[0]

    # dv/dt = -damping*v - x^3 + drive_amp*sin(omega*t)
    res[n:] = -damping * v - x**3 + drive_amp * np.sin(omega * t) + I_cpl[1]

    return res
