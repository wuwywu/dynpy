# encoding: utf-8
"""Huber-Braun 神经元模型，四变量。

模型
----
    C_m*dV/dt = I_cpl_V - I_d - I_r - I_sd - I_sr - I_L
    da_r/dt   = phi_T*(a_r_inf - a_r)/tau_r + I_cpl_r
    da_sd/dt  = phi_T*(a_sd_inf - a_sd)/tau_sd + I_cpl_sd
    da_sr/dt  = phi_T*(-eta*I_sd - theta*a_sr)/tau_sr + I_cpl_sr

四个变量是膜电位 V、恢复门控 a_r、慢去极化门控 a_sd、慢复极化门控 a_sr。
其中 a_d 是瞬时激活的去极化通道，不需要积分，直接由 V 算出。
该模型能刻画簇放电，慢去极化与慢复极化门控负责产生 burst 的慢节律。

状态布局
--------
    N_vars = 4，y 的长度为 4N
    y[:n_node]       V
    y[n_node:2N]     a_r
    y[2N:3N]         a_sd
    y[3N:]           a_sr

参数个数
--------
    23 个，见函数说明。
"""

import numpy as np
from numba import njit


INFO = {
    'Huber_Braun_model': {
        'name': 'Huber_Braun',
        'n_state': 4,
        'state': ['V', 'a_r', 'a_sd', 'a_sr'],
        'params': {'g_d': 1.5, 'g_r': 2.0, 'g_sd': 0.25, 'g_sr': 0.4, 'g_L': 0.1, 'E_d': 50.0, 'E_r': -90.0, 'E_sd': 50.0, 'E_sr': -90.0, 'E_L': -60.0, 's_d': 0.25, 's_r': 0.25, 's_sd': 0.09, 'V_0d': -25.0, 'V_0r': -25.0, 'V_0sd': -40.0, 'tau_r': 2.0, 'tau_sd': 10.0, 'tau_sr': 20.0, 'eta': 0.012, 'theta': 0.17, 'C_m': 1.0, 'temperature': 25.0},
        'y0': [-60.0, 0.1, 0.1, 0.1],
        'method': 'LSODA',
    },
}

@njit(cache=True)
def Huber_Braun_model(t, y, I_cpl=(0., 0., 0., 0.),
                      g_d=1.5, g_r=2.0, g_sd=0.25, g_sr=0.4, g_L=0.1,
                      E_d=50., E_r=-90., E_sd=50., E_sr=-90., E_L=-60.,
                      s_d=0.25, s_r=0.25, s_sd=0.09,
                      V_0d=-25., V_0r=-25., V_0sd=-40.,
                      tau_r=2., tau_sd=10., tau_sr=20.,
                      eta=0.012, theta=0.17, C_m=1., temperature=25.):
    """Huber-Braun 节点在某一时刻的导数。

    签名满足 fun(t, y, *args) 约定，可直接交给 solve_ivp 或定步长算法。
    该模型含多组时间常数，刚性较强，solve_ivp 建议用 LSODA 或 Radau。
    模型参数直接写在签名上，各自带默认值，要改哪个按名传，不用构造 params 元组。

    参数
    ----
    t : float
        当前时间。模型自治，导数不显含 t。
    y : ndarray, shape (4N,)
        展平状态，依次是 V、a_r、a_sd、a_sr 四段，每段长度 n_node。
    I_cpl : tuple 或 ndarray
        外部耦合电流，四分量依次对应 V、a_r、a_sd、a_sr。
    g_d : float
        去极化通道电导，默认 1.5。
    g_r : float
        恢复通道电导，默认 2.0。
    g_sd : float
        慢去极化通道电导，默认 0.25。
    g_sr : float
        慢复极化通道电导，默认 0.4。
    g_L : float
        漏电流电导，默认 0.1。
    E_d : float
        去极化通道反转电位，默认 50。
    E_r : float
        恢复通道反转电位，默认 -90。
    E_sd : float
        慢去极化通道反转电位，默认 50。
    E_sr : float
        慢复极化通道反转电位，默认 -90。
    E_L : float
        漏电流反转电位，默认 -60。
    s_d : float
        去极化门控激活曲线斜率，默认 0.25。
    s_r : float
        恢复门控激活曲线斜率，默认 0.25。
    s_sd : float
        慢去极化门控激活曲线斜率，默认 0.09。
    V_0d : float
        去极化门控半激活电位，默认 -25。
    V_0r : float
        恢复门控半激活电位，默认 -25。
    V_0sd : float
        慢去极化门控半激活电位，默认 -40。
    tau_r : float
        恢复门控时间常数，默认 2。
    tau_sd : float
        慢去极化门控时间常数，默认 10。
    tau_sr : float
        慢复极化门控时间常数，默认 20。
    eta : float
        慢去极化电流对慢复极化门控的耦合系数，默认 0.012。
    theta : float
        慢复极化门控自身的泄漏系数，默认 0.17。
    C_m : float
        膜电容，默认 1。
    temperature : float
        摄氏温度，用于温度修正，默认 25。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(Huber_Braun_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    单节点初值，顺序是 (V, a_r, a_sd, a_sr)：
        y0 = np.array([-60., 0.1, 0.1, 0.1])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([-60., 0.1, 0.1, 0.1]), np.ones(n_node)).ravel()
    门控变量取 0.1 是给一个非零起点，避免第一步门控电流全为零。
    这组值下 V 在约 [-67, 3] 之间放电，a_r、a_sd、a_sr 在 0 到 0.7 之间起伏。
    该模型刚性，solve_ivp 用 LSODA 或 Radau。

    返回
    ----
    ndarray, shape (4N,)
        导数，依次是 dV/dt、da_r/dt、da_sd/dt、da_sr/dt 四段。
    """
    n = y.size // 4
    V = y[:n]
    a_r = y[n:2 * n]
    a_sd = y[2 * n:3 * n]
    a_sr = y[3 * n:]

    # 电导与门控速率的温度修正，两者 Q10 不同
    rho_T = 1.3 ** ((temperature - 25) / 10)
    phi_T = 3.0 ** ((temperature - 25) / 10)

    # 去极化通道瞬时激活，不需要积分
    a_d = 1.0 / (1.0 + np.exp(-s_d * (V - V_0d)))

    # 恢复门控趋于稳态值 a_r_inf
    a_r_inf = 1.0 / (1.0 + np.exp(-s_r * (V - V_0r)))
    da_r = phi_T * (a_r_inf - a_r) / tau_r + I_cpl[1]

    # 慢去极化门控趋于稳态值 a_sd_inf
    a_sd_inf = 1.0 / (1.0 + np.exp(-s_sd * (V - V_0sd)))
    da_sd = phi_T * (a_sd_inf - a_sd) / tau_sd + I_cpl[2]

    # 慢去极化电流，驱动慢复极化门控
    I_sd = rho_T * g_sd * a_sd * (V - E_sd)

    # 慢复极化门控，受慢去极化电流与自身泄漏共同作用
    da_sr = phi_T * (-eta * I_sd - theta * a_sr) / tau_sr + I_cpl[3]

    # 四类电流
    I_d = rho_T * g_d * a_d * (V - E_d)
    I_r = rho_T * g_r * a_r * (V - E_r)
    I_sr = rho_T * g_sr * a_sr * (V - E_sr)
    I_L = g_L * (V - E_L)

    # 膜电位导数
    dV = (I_cpl[0] - I_d - I_r - I_sd - I_sr - I_L) / C_m

    res = np.zeros_like(y)
    res[:n] = dV
    res[n:2 * n] = da_r
    res[2 * n:3 * n] = da_sd
    res[3 * n:] = da_sr

    return res
