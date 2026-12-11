# encoding: utf-8
"""Lyapunov 指数工具。

衡量动力系统相邻轨道的平均分离速率，是判断混沌、研究同步稳定性的通用量。
指数为正表示方向上轨道指数分离，系统在该方向混沌；为负表示方向收缩。

这里不区分独立的主稳定性函数（MSF）模块。MSF 就是把雅可比写成
Df - gamma DH，再用同一个 Lyapunov 函数计算，gamma 是耦合强度与
Laplacian 特征值的乘积。由于右端函数和雅可比共用同一组透传参数，
两者签名必须一致，MSF 时右端函数也接 gamma 但不使用它。
有向拓扑特征值为复数时，用复数状态和复数雅可比。

通用工具：
    numerical_jacobian       中心差分数值雅可比，所有 numerical 入口内部都调它

按系统形态和是否提供解析雅可比选函数：

    连续系统
        max_lyapunov_exponent          最大指数，给解析雅可比，单向量 Benettin
        lyapunov_spectrum              全部指数，给解析雅可比，QR 重正交
        max_lyapunov_exponent_numerical       最大指数，不给雅可比，中心差分数值求

    离散映射
        max_lyapunov_exponent_discrete       最大指数，给解析雅可比
        lyapunov_spectrum_discrete           全部指数，给解析雅可比
        max_lyapunov_exponent_discrete_numerical    最大指数，不给雅可比，中心差分

    延迟系统（单延迟和多延迟同一套，延迟个数由 taus 长度决定）
        max_lyapunov_exponent_delay            连续，给解析延迟雅可比
        max_lyapunov_exponent_delay_discrete   离散，给解析延迟雅可比
        max_lyapunov_exponent_delay_numerical         连续，不给雅可比，中心差分

连续系统的右端和雅可比签名满足框架 fun(t, y) 约定：

    fun(t, x, *args)            返回导数
    jac(t, x, *args)            返回 (n_dim, n_dim) 雅可比

延迟系统的延迟状态收在一个数组里，单延迟就是该数组长度为 1：

    fun_delay(t, x, x_delayed, *args)
        x_delayed 形状 (n_delay, n_dim)，按 taus 顺序给各延迟时刻的状态
    jac_delay(t, x, x_delayed, *args)
        返回 (J, J_delayed)，J 形状 (n_dim, n_dim) 是当前项雅可比，
        J_delayed 形状 (n_delay, n_dim, n_dim)，每一层对应一根延迟线

MSF 用法示例，右端函数和雅可比都接 gamma，右端函数里不使用，再调标准函数：

    @njit(cache=True)
    def fun_msf(t, x, gamma):
        return ...        # 节点自身右端，gamma 不参与

    @njit(cache=True)
    def jac_msf(t, x, gamma):
        Df = ...        # 节点自身雅可比
        DH = ...        # 耦合函数雅可比
        return Df - gamma * DH
    mle = max_lyapunov_exponent(fun_msf, jac_msf, x0, dt,
                                n_forward, n_compute, gamma)

所有计算都在 numba 里完成，可以整段编译进仿真和分析流程，不跳出 Python。
"""

import numpy as np
from numba import njit

try:
    from ..algorithms import RK4
except ImportError:
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))   # 本文件所在目录
    sys.path.append(os.path.dirname(here))             # 上一级目录
    from algorithms import RK4


# ============================== 数值雅可比 ==============================
@njit(cache=True)
def numerical_jacobian(fun, t, x, diff_h, *args):
    """中心差分数值雅可比，在没有解析雅可比时使用，形状 (n_dim, n_dim)。

    对每个状态方向分别前后扰动 diff_h，用两点函数值之差除以 2*diff_h。
    一次需要 2*n_dim 次函数求值，比解析雅可比慢，精度受 diff_h 影响。
    所有 numerical 入口内部都调它，也可以单独用来核对解析雅可比。

    参数
    ----
    fun : callable
        系统右端，签名 fun(t, x, *args)，连续和离散系统都适用。
    t : float
        当前时间，原样传给 fun。
    x : ndarray, shape (n_dim,)
        求雅可比所在的状态点。
    diff_h : float
        中心差分的扰动步长，太小受浮点舍入影响，太大截断误差增大。
    *args :
        透传给 fun 的额外参数。

    返回
    ----
    ndarray, shape (n_dim, n_dim)
        数值雅可比，第 j 列是输出对第 j 个状态分量的偏导。
    """
    n_dim = x.shape[0]
    J = np.zeros((n_dim, n_dim))
    for j in range(n_dim):
        xp = x.copy()
        xm = x.copy()
        xp[j] += diff_h
        xm[j] -= diff_h
        fp = fun(t, xp, *args)
        fm = fun(t, xm, *args)
        for i in range(n_dim):
            J[i, j] = (fp[i] - fm[i]) / (2. * diff_h)
    return J


# ============================== 连续系统 ==============================
@njit(cache=True)
def max_lyapunov_exponent(fun, jac, x0, dt, n_forward, n_compute, *args):
    """连续系统最大 Lyapunov 指数，给解析雅可比，单向量 Benettin 算法。

    先预演化 n_forward 步去瞬态，再让一个随机切向量随变分方程演化，
    每步累加切向量长度增长的对数后归一化，最后按总时间平均。

    参数
    ----
    fun : callable
        系统右端，签名 fun(t, x, *args)。
    jac : callable
        解析雅可比，签名 jac(t, x, *args)，返回 (n_dim, n_dim)。
    x0 : ndarray, shape (n_dim,)
        初始状态。
    dt : float
        积分步长。
    n_forward : int
        预演化去瞬态的步数。
    n_compute : int
        计算指数的步数，步数越多收敛越稳。
    *args :
        透传给 fun 和 jac 的额外参数。

    返回
    ----
    float
        最大 Lyapunov 指数。
    """
    t = 0.
    x = x0.copy()
    n_dim = x.shape[0]

    for _ in range(n_forward):
        x = RK4(fun, t, x, dt, *args)
        t += dt

    w = np.random.randn(n_dim)
    w /= np.linalg.norm(w)

    log_sum = 0.
    for _ in range(n_compute):
        J = jac(t, x, *args)
        w = _variational_rk4(J, w, dt)

        x = RK4(fun, t, x, dt, *args)
        t += dt

        w_norm = np.linalg.norm(w)
        log_sum += np.log(w_norm)
        w /= w_norm

    return log_sum / (n_compute * dt)


@njit(cache=True)
def lyapunov_spectrum(fun, jac, x0, dt, n_forward, n_compute, *args):
    """连续系统全部 Lyapunov 指数，给解析雅可比，用 QR 重正交。

    切空间取单位矩阵，每步变分 RK4 后做 QR 分解，累加 R 对角元的对数，
    得到按从大到小排列的完整指数谱。

    参数
    ----
    fun : callable
        系统右端，签名 fun(t, x, *args)。
    jac : callable
        解析雅可比，签名 jac(t, x, *args)，返回 (n_dim, n_dim)。
    x0 : ndarray, shape (n_dim,)
        初始状态。
    dt : float
        积分步长。
    n_forward : int
        预演化去瞬态的步数。
    n_compute : int
        计算指数的步数，步数越多收敛越稳。
    *args :
        透传给 fun 和 jac 的额外参数。

    返回
    ----
    ndarray, shape (n_dim,)
        全部 Lyapunov 指数，按从大到小排列。
    """
    t = 0.
    x = x0.copy()
    n_dim = x.shape[0]

    for _ in range(n_forward):
        x = RK4(fun, t, x, dt, *args)
        t += dt

    W = np.eye(n_dim)
    spectrum = np.zeros(n_dim)

    for _ in range(n_compute):
        J = np.ascontiguousarray(jac(t, x, *args))
        W = _variational_rk4(J, W, dt)

        x = RK4(fun, t, x, dt, *args)
        t += dt

        W, R = np.linalg.qr(W)
        W = np.ascontiguousarray(W)
        spectrum += np.log(np.abs(np.diag(R)))

    return spectrum / (n_compute * dt)


@njit(cache=True)
def max_lyapunov_exponent_numerical(fun, x0, dt, n_forward, n_compute,
                             diff_h=1e-6, *args):
    """连续系统最大 Lyapunov 指数，不给解析雅可比，每步中心差分求雅可比。

    算法流程与 max_lyapunov_exponent 相同，区别是每步的雅可比由
    numerical_jacobian 用有限差分得到，适合无法手推雅可比的场景。

    参数
    ----
    fun : callable
        系统右端，签名 fun(t, x, *args)。
    x0 : ndarray, shape (n_dim,)
        初始状态。
    dt : float
        积分步长。
    n_forward : int
        预演化去瞬态的步数。
    n_compute : int
        计算指数的步数，步数越多收敛越稳。
    diff_h : float
        中心差分的扰动步长，默认 1e-6，太小受浮点舍入影响，太大截断误差增大。
    *args :
        透传给 fun 的额外参数。

    返回
    ----
    float
        最大 Lyapunov 指数。
    """
    t = 0.
    x = x0.copy()
    n_dim = x.shape[0]

    for _ in range(n_forward):
        x = RK4(fun, t, x, dt, *args)
        t += dt

    w = np.random.randn(n_dim)
    w /= np.linalg.norm(w)

    log_sum = 0.
    for _ in range(n_compute):
        J = numerical_jacobian(fun, t, x, diff_h, *args)
        w = _variational_rk4(J, w, dt)

        x = RK4(fun, t, x, dt, *args)
        t += dt

        w_norm = np.linalg.norm(w)
        log_sum += np.log(w_norm)
        w /= w_norm

    return log_sum / (n_compute * dt)


# ============================== 离散系统 ==============================
@njit(cache=True)
def max_lyapunov_exponent_discrete(fun, jac, x0, n_forward, n_compute, *args):
    """离散映射最大 Lyapunov 指数，给解析雅可比。

    每步切向量直接乘当前雅可比，再累加长度增长的对数后归一化，
    离散映射一步对应一个时间单位，结果不再除以 dt。

    参数
    ----
    fun : callable
        映射规则，签名 fun(t, x, *args)。
    jac : callable
        解析雅可比，签名 jac(t, x, *args)，一维时返回标量或 (1,1)。
    x0 : ndarray, shape (n_dim,)
        初始状态。
    n_forward : int
        预演化去瞬态的迭代次数。
    n_compute : int
        计算指数的迭代次数。
    *args :
        透传给 fun 和 jac 的额外参数。

    返回
    ----
    float
        最大 Lyapunov 指数。
    """
    t = 0
    x = x0.copy()
    n_dim = x.shape[0]

    for _ in range(n_forward):
        x = fun(t, x, *args)
        t += 1

    w = np.random.randn(n_dim)
    w /= np.linalg.norm(w)

    log_sum = 0.
    for _ in range(n_compute):
        J = jac(t, x, *args)
        if n_dim == 1:
            J = J.reshape(1, 1)
        w = J @ w

        x = fun(t, x, *args)
        t += 1

        w_norm = np.linalg.norm(w)
        log_sum += np.log(w_norm)
        w /= w_norm

    return log_sum / n_compute


@njit(cache=True)
def lyapunov_spectrum_discrete(fun, jac, x0, n_forward, n_compute, *args):
    """离散映射全部 Lyapunov 指数，给解析雅可比，用 QR 重正交。

    参数
    ----
    fun : callable
        映射规则，签名 fun(t, x, *args)。
    jac : callable
        解析雅可比，签名 jac(t, x, *args)，一维时返回标量或 (1,1)。
    x0 : ndarray, shape (n_dim,)
        初始状态。
    n_forward : int
        预演化去瞬态的迭代次数。
    n_compute : int
        计算指数的迭代次数。
    *args :
        透传给 fun 和 jac 的额外参数。

    返回
    ----
    ndarray, shape (n_dim,)
        全部 Lyapunov 指数，按从大到小排列。
    """
    t = 0
    x = x0.copy()
    n_dim = x.shape[0]

    for _ in range(n_forward):
        x = fun(t, x, *args)
        t += 1

    W = np.eye(n_dim)
    spectrum = np.zeros(n_dim)

    for _ in range(n_compute):
        J = jac(t, x, *args)
        if n_dim == 1:
            J = J.reshape(1, 1)
        W = np.ascontiguousarray(J) @ W

        x = fun(t, x, *args)
        t += 1

        W, R = np.linalg.qr(W)
        W = np.ascontiguousarray(W)
        spectrum += np.log(np.abs(np.diag(R)))

    return spectrum / n_compute


@njit(cache=True)
def max_lyapunov_exponent_discrete_numerical(fun, x0, n_forward, n_compute,
                                     diff_h=1e-6, *args):
    """离散映射最大 Lyapunov 指数，不给解析雅可比，每步中心差分求雅可比。

    算法流程与 max_lyapunov_exponent_discrete 相同，区别是每步的雅可比由
    numerical_jacobian 用有限差分得到，适合无法手推雅可比的离散映射。

    参数
    ----
    fun : callable
        映射规则，签名 fun(t, x, *args)。
    x0 : ndarray, shape (n_dim,)
        初始状态。
    n_forward : int
        预演化去瞬态的迭代次数。
    n_compute : int
        计算指数的迭代次数。
    diff_h : float
        中心差分的扰动步长，默认 1e-6，太小受浮点舍入影响，太大截断误差增大。
    *args :
        透传给 fun 的额外参数。

    返回
    ----
    float
        最大 Lyapunov 指数。
    """
    t = 0
    x = x0.copy()
    n_dim = x.shape[0]

    for _ in range(n_forward):
        x = fun(t, x, *args)
        t += 1

    w = np.random.randn(n_dim)
    w /= np.linalg.norm(w)

    log_sum = 0.
    for _ in range(n_compute):
        J = numerical_jacobian(fun, t, x, diff_h, *args)
        w = J @ w

        x = fun(t, x, *args)
        t += 1

        w_norm = np.linalg.norm(w)
        log_sum += np.log(w_norm)
        w /= w_norm

    return log_sum / n_compute


# ============================== 延迟系统 ==============================
@njit(cache=True)
def max_lyapunov_exponent_delay(fun_delay, jac_delay, x0, taus, dt,
                                n_forward, n_compute, *args):
    """延迟连续系统最大 Lyapunov 指数，给解析延迟雅可比。

    单延迟和多延迟统一处理，延迟个数由 taus 长度决定。历史缓冲区按最大
    延迟定长度，环形写入，每根延迟线按自己的延迟步数回读历史。
    微扰在整个历史空间上归一化，累加其长度增长的对数。

    参数
    ----
    fun_delay : callable
        延迟系统右端，签名 fun_delay(t, x, x_delayed, *args)。
    jac_delay : callable
        延迟雅可比，签名 jac_delay(t, x, x_delayed, *args)，
        返回 (J, J_delayed)。
    x0 : ndarray, shape (n_dim,)
        初始状态，历史缓冲区初始全部填该值。
    taus : ndarray, shape (n_delay,)
        各延迟时长，单延迟传长度为 1 的数组。
    dt : float
        积分步长。
    n_forward : int
        预演化去瞬态的步数。
    n_compute : int
        计算指数的步数。
    *args :
        透传给 fun_delay 和 jac_delay 的额外参数。

    返回
    ----
    float
        最大 Lyapunov 指数。
    """
    t = 0.
    n_dim = x0.shape[0]
    n_delay = taus.shape[0]

    delay_steps = np.empty(n_delay, np.int64)
    n_slot_max = 0
    for k in range(n_delay):
        d = int(round(taus[k] / dt))
        delay_steps[k] = d
        if d > n_slot_max:
            n_slot_max = d
    n_slot = n_slot_max + 1

    x_hist = np.empty((n_dim, n_slot))
    for s in range(n_slot):
        x_hist[:, s] = x0
    delta_hist = np.zeros((n_dim, n_slot))

    cur = 0

    for i in range(n_dim):
        for s in range(n_slot):
            delta_hist[i, s] = np.random.randn()
    delta_hist /= np.linalg.norm(delta_hist)

    for _ in range(n_forward):
        x_delayed = np.empty((n_delay, n_dim))
        for k in range(n_delay):
            dpos = (cur - delay_steps[k]) % n_slot
            x_delayed[k] = x_hist[:, dpos]
        x_new = _rk4_delay(fun_delay, t, x_hist[:, cur], x_delayed, dt, *args)
        cur = (cur + 1) % n_slot
        x_hist[:, cur] = x_new
        t += dt

    log_sum = 0.
    for _ in range(n_compute):
        x_delayed = np.empty((n_delay, n_dim))
        delta_delayed = np.empty((n_delay, n_dim))
        for k in range(n_delay):
            dpos = (cur - delay_steps[k]) % n_slot
            x_delayed[k] = x_hist[:, dpos]
            delta_delayed[k] = delta_hist[:, dpos]

        x_cur = np.ascontiguousarray(x_hist[:, cur])
        delta_cur = np.ascontiguousarray(delta_hist[:, cur])
        J, J_delayed = jac_delay(t, x_cur, x_delayed, *args)

        delta_new = _variational_rk4_delay(J, J_delayed, delta_cur,
                                           delta_delayed, dt)
        nxt = (cur + 1) % n_slot
        delta_hist[:, nxt] = delta_new

        d_norm = np.linalg.norm(delta_hist)
        delta_hist /= d_norm
        log_sum += np.log(np.maximum(d_norm, 1e-10))

        x_new = _rk4_delay(fun_delay, t, x_cur, x_delayed, dt, *args)
        x_hist[:, nxt] = x_new
        cur = nxt
        t += dt

    return log_sum / (n_compute * dt)


@njit(cache=True)
def max_lyapunov_exponent_delay_discrete(fun_delay, jac_delay, x0, taus,
                                         n_forward, n_compute, *args):
    """延迟离散映射最大 Lyapunov 指数，给解析延迟雅可比。

    缓冲机制与连续延迟版一致，区别是微扰直接按当前项和延迟项的
    雅可比线性组合，不做 RK4，一步对应一个时间单位。

    参数
    ----
    fun_delay : callable
        延迟映射规则，签名 fun_delay(t, x, x_delayed, *args)。
    jac_delay : callable
        延迟雅可比，签名 jac_delay(t, x, x_delayed, *args)，
        返回 (J, J_delayed)。
    x0 : ndarray, shape (n_dim,)
        初始状态，历史缓冲区初始全部填该值。
    taus : ndarray, shape (n_delay,)
        各延迟的迭代步数，取整数，单延迟传长度为 1 的数组。
    n_forward : int
        预演化去瞬态的迭代次数。
    n_compute : int
        计算指数的迭代次数。
    *args :
        透传给 fun_delay 和 jac_delay 的额外参数。

    返回
    ----
    float
        最大 Lyapunov 指数。
    """
    t = 0
    n_dim = x0.shape[0]
    n_delay = taus.shape[0]

    delay_steps = np.empty(n_delay, np.int64)
    n_slot_max = 0
    for k in range(n_delay):
        d = int(round(taus[k]))
        delay_steps[k] = d
        if d > n_slot_max:
            n_slot_max = d
    n_slot = n_slot_max + 1

    x_hist = np.empty((n_dim, n_slot))
    for s in range(n_slot):
        x_hist[:, s] = x0
    delta_hist = np.zeros((n_dim, n_slot))

    cur = 0

    for i in range(n_dim):
        for s in range(n_slot):
            delta_hist[i, s] = np.random.randn()
    delta_hist /= np.linalg.norm(delta_hist)

    for _ in range(n_forward):
        x_delayed = np.empty((n_delay, n_dim))
        for k in range(n_delay):
            dpos = (cur - delay_steps[k]) % n_slot
            x_delayed[k] = x_hist[:, dpos]
        x_new = fun_delay(t, x_hist[:, cur], x_delayed, *args)
        cur = (cur + 1) % n_slot
        x_hist[:, cur] = x_new
        t += 1

    log_sum = 0.
    for _ in range(n_compute):
        x_delayed = np.empty((n_delay, n_dim))
        delta_delayed = np.empty((n_delay, n_dim))
        for k in range(n_delay):
            dpos = (cur - delay_steps[k]) % n_slot
            x_delayed[k] = x_hist[:, dpos]
            delta_delayed[k] = delta_hist[:, dpos]

        x_cur = np.ascontiguousarray(x_hist[:, cur])
        delta_cur = np.ascontiguousarray(delta_hist[:, cur])
        J, J_delayed = jac_delay(t, x_cur, x_delayed, *args)

        delta_new = J @ delta_cur
        for k in range(n_delay):
            delta_new += J_delayed[k] @ delta_delayed[k]

        nxt = (cur + 1) % n_slot
        delta_hist[:, nxt] = delta_new

        d_norm = np.linalg.norm(delta_hist)
        delta_hist /= d_norm
        log_sum += np.log(np.maximum(d_norm, 1e-10))

        x_new = fun_delay(t, x_cur, x_delayed, *args)
        x_hist[:, nxt] = x_new
        cur = nxt
        t += 1

    return log_sum / n_compute


@njit(cache=True)
def max_lyapunov_exponent_delay_numerical(fun_delay, x0, taus, dt,
                                   n_forward, n_compute, diff_h=1e-6, *args):
    """延迟连续系统最大 Lyapunov 指数，不给解析雅可比，中心差分数值求。

    数值雅可比直接对延迟系统的完整右端求，分别扰动当前状态和各延迟状态，
    得到当前项雅可比 J 和各延迟项雅可比 J_delayed，再走标准延迟 Benettin。

    参数
    ----
    fun_delay : callable
        延迟系统右端，签名 fun_delay(t, x, x_delayed, *args)。
    x0 : ndarray, shape (n_dim,)
        初始状态，历史缓冲区初始全部填该值。
    taus : ndarray, shape (n_delay,)
        各延迟时长，单延迟传长度为 1 的数组。
    dt : float
        积分步长。
    n_forward : int
        预演化去瞬态的步数。
    n_compute : int
        计算指数的步数。
    diff_h : float
        中心差分的扰动步长，默认 1e-6，太小受浮点舍入影响，太大截断误差增大。
    *args :
        透传给 fun_delay 的额外参数。

    返回
    ----
    float
        最大 Lyapunov 指数。
    """
    t = 0.
    n_dim = x0.shape[0]
    n_delay = taus.shape[0]

    delay_steps = np.empty(n_delay, np.int64)
    n_slot_max = 0
    for k in range(n_delay):
        d = int(round(taus[k] / dt))
        delay_steps[k] = d
        if d > n_slot_max:
            n_slot_max = d
    n_slot = n_slot_max + 1

    x_hist = np.empty((n_dim, n_slot))
    for s in range(n_slot):
        x_hist[:, s] = x0
    delta_hist = np.zeros((n_dim, n_slot))

    cur = 0

    for i in range(n_dim):
        for s in range(n_slot):
            delta_hist[i, s] = np.random.randn()
    delta_hist /= np.linalg.norm(delta_hist)

    for _ in range(n_forward):
        x_delayed = np.empty((n_delay, n_dim))
        for k in range(n_delay):
            dpos = (cur - delay_steps[k]) % n_slot
            x_delayed[k] = x_hist[:, dpos]
        x_new = _rk4_delay(fun_delay, t, x_hist[:, cur], x_delayed, dt, *args)
        cur = (cur + 1) % n_slot
        x_hist[:, cur] = x_new
        t += dt

    log_sum = 0.
    for _ in range(n_compute):
        x_delayed = np.empty((n_delay, n_dim))
        delta_delayed = np.empty((n_delay, n_dim))
        for k in range(n_delay):
            dpos = (cur - delay_steps[k]) % n_slot
            x_delayed[k] = x_hist[:, dpos]
            delta_delayed[k] = delta_hist[:, dpos]

        x_cur = np.ascontiguousarray(x_hist[:, cur])
        delta_cur = np.ascontiguousarray(delta_hist[:, cur])

        # 数值求当前项雅可比
        J = np.zeros((n_dim, n_dim))
        for j in range(n_dim):
            xp = x_cur.copy()
            xm = x_cur.copy()
            xp[j] += diff_h
            xm[j] -= diff_h
            J[:, j] = (fun_delay(t, xp, x_delayed, *args)
                       - fun_delay(t, xm, x_delayed, *args)) / (2. * diff_h)

        # 数值求各延迟项雅可比
        J_delayed = np.zeros((n_delay, n_dim, n_dim))
        for k in range(n_delay):
            for j in range(n_dim):
                xdp = x_delayed.copy()
                xdm = x_delayed.copy()
                xdp[k, j] += diff_h
                xdm[k, j] -= diff_h
                J_delayed[k, :, j] = (
                    fun_delay(t, x_cur, xdp, *args)
                    - fun_delay(t, x_cur, xdm, *args)) / (2. * diff_h)

        delta_new = _variational_rk4_delay(J, J_delayed, delta_cur,
                                           delta_delayed, dt)
        nxt = (cur + 1) % n_slot
        delta_hist[:, nxt] = delta_new

        d_norm = np.linalg.norm(delta_hist)
        delta_hist /= d_norm
        log_sum += np.log(np.maximum(d_norm, 1e-10))

        x_new = _rk4_delay(fun_delay, t, x_cur, x_delayed, dt, *args)
        x_hist[:, nxt] = x_new
        cur = nxt
        t += dt

    return log_sum / (n_compute * dt)


# ##########################################################################
# 内部辅助函数
# ##########################################################################
# ============================== 单步 RK4 构件 ==============================
@njit(cache=True)
def _variational_rk4(J, W, dt):
    """变分方程的一步 RK4，雅可比在本步冻结，W 可以是切向量或切空间矩阵。

    参数
    ----
    J : ndarray, shape (n_dim, n_dim)
        本步冻结的雅可比。
    W : ndarray
        切向量 (n_dim,) 或切空间矩阵 (n_dim, n_dim)。
    dt : float
        积分步长。

    返回
    ----
    ndarray
        推进一步后的切向量或切空间，形状与 W 相同。
    """
    k1 = J @ W
    k2 = J @ (W + (dt / 2.) * k1)
    k3 = J @ (W + (dt / 2.) * k2)
    k4 = J @ (W + dt * k3)
    return W + (dt / 6.) * (k1 + 2 * k2 + 2 * k3 + k4)


@njit(cache=True)
def _rk4_delay(fun_delay, t, x, x_delayed, dt, *args):
    """延迟系统原状态的一步 RK4，中间点的延迟状态在本步内固定。

    参数
    ----
    fun_delay : callable
        延迟系统右端，签名 fun_delay(t, x, x_delayed, *args)。
    t : float
        当前时间。
    x : ndarray, shape (n_dim,)
        当前状态。
    x_delayed : ndarray, shape (n_delay, n_dim)
        各延迟时刻的状态，本步内固定不变。
    dt : float
        积分步长。
    *args :
        透传给 fun_delay 的额外参数。

    返回
    ----
    ndarray, shape (n_dim,)
        推进一步后的状态。
    """
    k1 = fun_delay(t, x, x_delayed, *args)
    k2 = fun_delay(t + dt / 2., x + (dt / 2.) * k1, x_delayed, *args)
    k3 = fun_delay(t + dt / 2., x + (dt / 2.) * k2, x_delayed, *args)
    k4 = fun_delay(t + dt, x + dt * k3, x_delayed, *args)
    return x + (dt / 6.) * (k1 + 2 * k2 + 2 * k3 + k4)


@njit(cache=True)
def _variational_rk4_delay(J, J_delayed, delta, delta_delayed, dt):
    """延迟系统变分方程的一步 RK4，当前项随斜率推进，各延迟项固定。

    参数
    ----
    J : ndarray, shape (n_dim, n_dim)
        当前项雅可比。
    J_delayed : ndarray, shape (n_delay, n_dim, n_dim)
        各延迟项的雅可比，每一层对应一根延迟线。
    delta : ndarray, shape (n_dim,)
        当前状态的切向量。
    delta_delayed : ndarray, shape (n_delay, n_dim)
        各延迟状态对应的切向量。
    dt : float
        积分步长。

    返回
    ----
    ndarray, shape (n_dim,)
        推进一步后的切向量。
    """
    n_delay = J_delayed.shape[0]

    g1 = J @ delta
    for k in range(n_delay):
        g1 += J_delayed[k] @ delta_delayed[k]

    d2 = delta + (dt / 2.) * g1
    g2 = J @ d2
    for k in range(n_delay):
        g2 += J_delayed[k] @ delta_delayed[k]

    d3 = delta + (dt / 2.) * g2
    g3 = J @ d3
    for k in range(n_delay):
        g3 += J_delayed[k] @ delta_delayed[k]

    d4 = delta + dt * g3
    g4 = J @ d4
    for k in range(n_delay):
        g4 += J_delayed[k] @ delta_delayed[k]

    return delta + (dt / 6.) * (g1 + 2 * g2 + 2 * g3 + g4)
