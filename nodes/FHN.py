# encoding: utf-8
"""FitzHugh-Nagumo 节点，二变量可激发振子。

模型
----
    dv/dt = v - v^3/3 - w + I_ext + I_cpl_v
    dw/dt = a*(v + c - b*w) + I_cpl_w

v 是膜电位，w 是恢复变量。这是 Hodgkin-Huxley 的简化模型，
可以产生静息、周期放电和可激发三类行为。

状态布局
--------
    N_vars = 2，y 的长度为 2N
    y[:n_node]  对应 v
    y[n_node:]  对应 w

参数个数
--------
    FHN_model     : 4 个
    FHN_mag_model : 10 个
"""

import numpy as np
from numba import njit


INFO = {
    'FHN_model': {
        'name': 'FHN',
        'n_state': 2,
        'state': ['v', 'w'],
        'params': {'a': 0.08, 'b': 0.8, 'c': 0.7, 'I_ext': 1.0},
        'y0': [0.1, 0.1],
        'method': 'RK45',
    },
    'FHN_mag_model': {
        'name': 'FHN_mag',
        'n_state': 3,
        'state': ['v', 'w', 'phi'],
        'params': {'a': 0.5, 'b': 0.025, 'c': 1.0, 'lamda': 0.1, 'beta': 0.02, 'k': 1.0, 'k1': 0.5, 'k2': 0.9, 'phi_ext': 2.4, 'Iex': 0.0},
        'y0': [0.1, 0.1, 0.1],
        'method': 'RK45',
    },
}

@njit(cache=True)
def FHN_model(t, y, I_cpl=(0., 0.), a=0.08, b=0.8, c=0.7, I_ext=1.0):
    """FHN 节点在某一时刻的导数。

    可以直接交给 solve_ivp，也可以交给 algorithms 里的定步长方法。
    签名满足 fun(t, y, *args) 约定。模型参数直接写在签名上，各自带默认值，
    要改哪个就按名传哪个，不用再构造 params 元组。

    参数
    ----
    t : float
        当前时间。模型自治，导数不显含 t，保留该参数只为接口一致。
    y : ndarray, shape (2N,)
        展平状态。前 n_node 个是 v，后 n_node 个是 w，n_node 是节点数。
    I_cpl : tuple 或 ndarray
        外部耦合电流，按变量分量给出，依次是 v 分量、w 分量。
        传元组时各分量是标量，所有节点共用同一耦合电流；
        传形状 (2, n_node) 的数组时逐节点不同。
    a : float
        恢复变量 w 的时间尺度，默认 0.08。a 越小，w 变化越慢。
    b : float
        恢复变量 w 对 v 的增益，默认 0.8。
    c : float
        恢复变量 w 的偏移量，默认 0.7。
    I_ext : float
        恒定外部激励电流，默认 1.0。

    改参数的方式
    ------------
    直接调用时按关键字改，其余保持默认：
        FHN_model(t, y, a=0.1)
    交给 RK4 时，参数位置透传，也可以一个都不传，全部用默认：
        RK4(FHN_model, t, y, dt)
        RK4(FHN_model, t, y, dt, (0., 0.), 0.1, 0.8, 0.7, 1.0)
    参数名和 INFO 里 params 字典的键完全一致，默认值也一致。

    推荐参数与初始值
    ----------------
    参数保持默认即可产生持续极限环振荡。
    单节点初值，顺序是 (v, w)：
        y0 = np.array([0.1, 0.1])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([0.1, 0.1]), np.ones(n_node)).ravel()
    这组值下 v 在约 [-1.9, 2.0] 之间往复振荡。

    返回
    ----
    ndarray, shape (2N,)
        与 y 同形状的导数，前 n_node 个是 dv/dt，后 n_node 个是 dw/dt。
        返回新数组，不修改 y 与 I_cpl。
    """
    n = y.size // 2
    v = y[:n]
    w = y[n:]

    res = np.zeros_like(y)

    # dv/dt = v - v^3/3 - w + I_ext + 耦合电流
    res[:n] = v - v**3 / 3 - w + I_ext + I_cpl[0]

    # dw/dt = a*(v + c - b*w) + 耦合电流
    res[n:] = a * (v + c - b * w) + I_cpl[1]

    return res


@njit(cache=True)
def FHN_mag_model(t, y, I_cpl=(0., 0., 0.),
                  a=0.5, b=0.025, c=1.0, lamda=0.1, beta=0.02, k=1.0,
                  k1=0.5, k2=0.9, phi_ext=2.4, Iex=0.0):
    """带磁通变量的 FHN 节点，三变量。

    模型
    ----
        dv/dt   = v*(v-a)*(1-v) - w + k*v*rho + Iex + I_cpl_v
        dw/dt   = b*(v - c*w) + I_cpl_w
        dphi/dt = k1*v - k2*phi + phi_ext + I_cpl_phi
        rho     = lamda + 3*beta*phi^2

    在 FHN 上额外加了一个磁通变量 phi，rho 是磁控忆阻器的非线性电阻项，
    用来描述电磁场对神经元放电的影响。

    参数
    ----
    t : float
        当前时间。模型自治，导数不显含 t。
    y : ndarray, shape (3N,)
        展平状态。依次是 v 段、w 段、phi 段，每段长度 n_node。
    I_cpl : tuple 或 ndarray
        外部耦合电流，三分量依次对应 v、w、phi。
    a : float
        v 的兴奋性阈值相关参数，默认 0.5。
    b : float
        恢复变量 w 对 v 的增益，默认 0.025。
    c : float
        恢复变量 w 的偏移量，默认 1.0。
    lamda : float
        磁通的线性系数，默认 0.1。
    beta : float
        磁通的非线性系数，默认 0.02，决定 rho 随 phi 的弯曲程度。
    k : float
        磁通对膜电位的反馈强度，默认 1.0。
    k1 : float
        phi 方程中 v 的驱动增益，默认 0.5。
    k2 : float
        phi 的泄漏系数，默认 0.9。
    phi_ext : float
        外部磁通，默认 2.4。
    Iex : float
        恒定外部激励电流，默认 0.0。

    参数名和 INFO 里 params 字典的键、默认值完全一致。
    全用默认时 RK4(FHN_mag_model, t, y, dt) 即可，要改参数时在末尾按位置加。

    推荐参数与初始值
    ----------------
    单节点初值，顺序是 (v, w, phi)：
        y0 = np.array([0.1, 0.1, 0.1])
    n_node 个节点用同一初值：
        y0 = np.outer(np.array([0.1, 0.1, 0.1]), np.ones(n_node)).ravel()
    这组值下 v 在约 [-0.6, 1.6] 之间振荡，phi 缓慢增长到约 3.6。

    返回
    ----
    ndarray, shape (3N,)
        导数，依次是 dv/dt、dw/dt、dphi/dt 三段。
    """
    n = y.size // 3
    v = y[:n]
    w = y[n:2 * n]
    phi = y[2 * n:]

    # 磁控忆阻器的非线性电阻项
    rho = lamda + 3. * beta * phi**2

    res = np.zeros_like(y)

    # dv/dt = v*(v-a)*(1-v) - w + k*v*rho + Iex + 耦合电流
    res[:n] = v * (v - a) * (1 - v) - w + k * v * rho + Iex + I_cpl[0]

    # dw/dt = b*(v - c*w) + 耦合电流
    res[n:2 * n] = b * (v - c * w) + I_cpl[1]

    # dphi/dt = k1*v - k2*phi + phi_ext + 耦合电流
    res[2 * n:] = k1 * v - k2 * phi + phi_ext + I_cpl[2]

    return res