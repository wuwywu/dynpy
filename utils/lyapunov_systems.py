# encoding: utf-8
"""Lyapunov 测试系统的右端函数与解析雅可比，只通过子模块访问。

计算 Lyapunov 指数时，右端函数和雅可比要满足 lyapunov 模块的签名约定，
这里把常用的经典混沌系统直接写好，不用每次在脚本里重新定义。
这些函数不提到包顶层，统一走子模块，避免和 nodes 层的同名 _model 混淆：

    import dynpy as dp
    lorenz = dp.lyapunov_systems.lorenz
    lorenz_jac = dp.lyapunov_systems.lorenz_jac

每个系统都给一对函数，参数都带默认值，直接调用走默认，要改参数时在
Lyapunov 入口末尾按位置透传。

连续系统
--------
    lorenz, lorenz_jac        Lorenz 混沌，3 维，sigma=10, rho=28, beta=8/3
    rossler, rossler_jac      Rossler 混沌，3 维，alpha=0.2, beta=0.2, gamma=9

离散映射
--------
    logistic_map, logistic_jac    logistic，1 维，r=4 时混沌，LE 等于 ln2
    henon_map, henon_jac          Henon，2 维，a=1.4, b=0.3

延迟系统（1 维，单延迟，配合 delay 系列入口）
--------
    mackey_glass, mackey_glass_jac    Mackey-Glass，a=0.2, b=0.1, c=10, tau=23
    ikeda, ikeda_jac                  带阻尼 Ikeda，a=20, b=1, c0=pi/4, tau=5
    ikeda_simple, ikeda_simple_jac    纯 sin 形式，tau=2*pi

用法示例
--------
    import dynpy as dp
    from dynpy.utils import lyapunov_systems as ls

    mle = dp.max_lyapunov_exponent(ls.lorenz, ls.lorenz_jac, x0, dt,
                                   n_forward, n_compute)
    mle_d = dp.max_lyapunov_exponent_delay(
        ls.mackey_glass, ls.mackey_glass_jac, x0, np.array([23.0]),
        dt, n_forward, n_compute)
"""

import numpy as np
from numba import njit


# ============================== 连续系统 ==============================
@njit(cache=True)
def lorenz(t, x, sigma=10., rho=28., beta=8. / 3.):
    """Lorenz 系统右端，3 维，签名 fun(t, x, *args)。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (3,)
        状态 (x, y, z)。
    sigma : float
        Prandtl 数，默认 10。
    rho : float
        Rayleigh 数，默认 28，处于混沌。
    beta : float
        几何因子，默认 8/3。

    返回
    ----
    ndarray, shape (3,)
        三个状态分量的导数。
    """
    r = np.empty_like(x)
    r[0] = sigma * (x[1] - x[0])
    r[1] = x[0] * (rho - x[2]) - x[1]
    r[2] = x[0] * x[1] - beta * x[2]
    return r


@njit(cache=True)
def lorenz_jac(t, x, sigma=10., rho=28., beta=8. / 3.):
    """Lorenz 系统的解析雅可比，3 乘 3。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (3,)
        求雅可比所在的状态点。
    sigma : float
        Prandtl 数，默认 10。
    rho : float
        Rayleigh 数，默认 28。
    beta : float
        几何因子，默认 8/3。

    返回
    ----
    ndarray, shape (3, 3)
        Lorenz 雅可比，第 j 列是导数对第 j 个状态分量的偏导。
    """
    J = np.zeros((3, 3))
    J[0, 0], J[0, 1] = -sigma, sigma
    J[1, 0], J[1, 1], J[1, 2] = rho - x[2], -1., -x[0]
    J[2, 0], J[2, 1], J[2, 2] = x[1], x[0], -beta
    return J


@njit(cache=True)
def rossler(t, x, alpha=0.2, beta=0.2, gamma=9.):
    """Rossler 系统右端，3 维，签名 fun(t, x, *args)。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (3,)
        状态 (x, y, z)。
    alpha : float
        y 方向的耗散系数，默认 0.2。
    beta : float
        z 方程的常数项，默认 0.2。
    gamma : float
        z 方向的折叠参数，默认 9。

    返回
    ----
    ndarray, shape (3,)
        三个状态分量的导数。
    """
    r = np.empty_like(x)
    r[0] = -x[1] - x[2]
    r[1] = x[0] + alpha * x[1]
    r[2] = beta + x[2] * (x[0] - gamma)
    return r


@njit(cache=True)
def rossler_jac(t, x, alpha=0.2, beta=0.2, gamma=9.):
    """Rossler 系统的解析雅可比，3 乘 3。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (3,)
        求雅可比所在的状态点。
    alpha : float
        y 方向的耗散系数，默认 0.2。
    beta : float
        z 方程的常数项，默认 0.2。
    gamma : float
        z 方向的折叠参数，默认 9。

    返回
    ----
    ndarray, shape (3, 3)
        Rossler 雅可比，第 j 列是导数对第 j 个状态分量的偏导。
    """
    J = np.zeros((3, 3))
    J[0, 1], J[0, 2] = -1., -1.
    J[1, 0], J[1, 1] = 1., alpha
    J[2, 0], J[2, 2] = x[2], x[0] - gamma
    return J


# ============================== 离散映射 ==============================
@njit(cache=True)
def logistic_map(t, x, r=4.):
    """logistic 映射右端，1 维，签名 fun(t, x, *args)。

    参数
    ----
    t : int
        迭代步数，不直接使用。
    x : ndarray, shape (1,)
        当前状态，取 0 到 1 之间。
    r : float
        控制参数，默认 4，此时混沌。

    返回
    ----
    ndarray, shape (1,)
        下一步状态。
    """
    y = np.empty_like(x)
    y[0] = r * x[0] * (1. - x[0])
    return y


@njit(cache=True)
def logistic_jac(t, x, r=4.):
    """logistic 映射的解析雅可比，1 乘 1。

    参数
    ----
    t : int
        迭代步数，不直接使用。
    x : ndarray, shape (1,)
        求雅可比所在的状态点。
    r : float
        控制参数，默认 4。

    返回
    ----
    ndarray, shape (1, 1)
        logistic 雅可比，唯一元素是 r(1 - 2x)。
    """
    J = np.zeros((1, 1))
    J[0, 0] = r * (1. - 2. * x[0])
    return J


@njit(cache=True)
def henon_map(t, x, a=1.4, b=0.3):
    """Henon 映射右端，2 维，签名 fun(t, x, *args)。

    参数
    ----
    t : int
        迭代步数，不直接使用。
    x : ndarray, shape (2,)
        当前状态 (x, y)。
    a : float
        非线性项系数，默认 1.4。
    b : float
        收缩系数，默认 0.3。

    返回
    ----
    ndarray, shape (2,)
        下一步状态。
    """
    y = np.empty_like(x)
    y[0] = 1. - a * x[0] ** 2 + x[1]
    y[1] = b * x[0]
    return y


@njit(cache=True)
def henon_jac(t, x, a=1.4, b=0.3):
    """Henon 映射的解析雅可比，2 乘 2。

    参数
    ----
    t : int
        迭代步数，不直接使用。
    x : ndarray, shape (2,)
        求雅可比所在的状态点。
    a : float
        非线性项系数，默认 1.4。
    b : float
        收缩系数，默认 0.3。

    返回
    ----
    ndarray, shape (2, 2)
        Henon 雅可比，行列式为常数 -b。
    """
    J = np.zeros((2, 2))
    J[0, 0], J[0, 1] = -2. * a * x[0], 1.
    J[1, 0] = b
    return J


# ============================== 延迟系统 ==============================
@njit(cache=True)
def mackey_glass(t, x, x_delayed, a=0.2, b=0.1, c=10.):
    """Mackey-Glass 延迟系统右端，1 维，签名 fun_delay(t, x, x_delayed, *args)。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (1,)
        当前状态。
    x_delayed : ndarray, shape (1, 1)
        延迟时刻的状态，单延迟长度为 1。
    a : float
        反馈增益，默认 0.2。
    b : float
        当前项衰减率，默认 0.1。
    c : float
        反馈饱和指数，默认 10。

    返回
    ----
    ndarray, shape (1,)
        当前状态的导数。
    """
    r = np.empty_like(x)
    xt = x_delayed[0, 0]
    r[0] = a * xt / (1. + xt ** c) - b * x[0]
    return r


@njit(cache=True)
def mackey_glass_jac(t, x, x_delayed, a=0.2, b=0.1, c=10.):
    """Mackey-Glass 的解析延迟雅可比，返回当前项和延迟项一对。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (1,)
        当前状态。
    x_delayed : ndarray, shape (1, 1)
        延迟时刻的状态。
    a : float
        反馈增益，默认 0.2。
    b : float
        当前项衰减率，默认 0.1。
    c : float
        反馈饱和指数，默认 10。

    返回
    ----
    J : ndarray, shape (1, 1)
        当前项雅可比，唯一元素为 -b。
    J_delayed : ndarray, shape (1, 1, 1)
        延迟项雅可比，唯一元素是反馈函数对延迟状态的导数。
    """
    J = np.zeros((1, 1))
    J_delayed = np.zeros((1, 1, 1))
    J[0, 0] = -b
    z = x_delayed[0, 0]
    J_delayed[0, 0, 0] = a * (1. / (1. + z ** c)
                              - c * z ** c / (1. + z ** c) ** 2)
    return J, J_delayed


@njit(cache=True)
def ikeda(t, x, x_delayed, a=20., b=1., c0=np.pi / 4.):
    """带阻尼 Ikeda 延迟系统右端，1 维。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (1,)
        当前状态。
    x_delayed : ndarray, shape (1, 1)
        延迟时刻的状态。
    a : float
        反馈增益，默认 20。
    b : float
        当前项衰减率，默认 1。
    c0 : float
        相位常数，默认 pi/4。

    返回
    ----
    ndarray, shape (1,)
        当前状态的导数。
    """
    r = np.empty_like(x)
    r[0] = a * np.sin(x_delayed[0, 0] - c0) ** 2 - b * x[0]
    return r


@njit(cache=True)
def ikeda_jac(t, x, x_delayed, a=20., b=1., c0=np.pi / 4.):
    """带阻尼 Ikeda 的解析延迟雅可比，返回当前项和延迟项一对。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (1,)
        当前状态。
    x_delayed : ndarray, shape (1, 1)
        延迟时刻的状态。
    a : float
        反馈增益，默认 20。
    b : float
        当前项衰减率，默认 1。
    c0 : float
        相位常数，默认 pi/4。

    返回
    ----
    J : ndarray, shape (1, 1)
        当前项雅可比，唯一元素为 -b。
    J_delayed : ndarray, shape (1, 1, 1)
        延迟项雅可比，等于 2a sin(x_tau-c0) cos(x_tau-c0)。
    """
    J = np.zeros((1, 1))
    J_delayed = np.zeros((1, 1, 1))
    J[0, 0] = -b
    angle = x_delayed[0, 0] - c0
    J_delayed[0, 0, 0] = 2. * a * np.sin(angle) * np.cos(angle)
    return J, J_delayed


@njit(cache=True)
def ikeda_simple(t, x, x_delayed):
    """纯 sin 形式 Ikeda 延迟系统右端，1 维，无参数。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (1,)
        当前状态。
    x_delayed : ndarray, shape (1, 1)
        延迟时刻的状态。

    返回
    ----
    ndarray, shape (1,)
        当前状态的导数，等于 sin(x_tau)。
    """
    r = np.empty_like(x)
    r[0] = np.sin(x_delayed[0, 0])
    return r


@njit(cache=True)
def ikeda_simple_jac(t, x, x_delayed):
    """纯 sin 形式 Ikeda 的解析延迟雅可比，返回当前项和延迟项一对。

    参数
    ----
    t : float
        当前时间，系统自治，不直接使用。
    x : ndarray, shape (1,)
        当前状态。
    x_delayed : ndarray, shape (1, 1)
        延迟时刻的状态。

    返回
    ----
    J : ndarray, shape (1, 1)
        当前项雅可比，无当前项，全零。
    J_delayed : ndarray, shape (1, 1, 1)
        延迟项雅可比，唯一元素为 cos(x_tau)。
    """
    J = np.zeros((1, 1))
    J_delayed = np.zeros((1, 1, 1))
    J_delayed[0, 0, 0] = np.cos(x_delayed[0, 0])
    return J, J_delayed
