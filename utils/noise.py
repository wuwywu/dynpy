# encoding: utf-8
"""噪声生成：高斯白噪声与高斯色噪声，全部用 numba 编译。

噪声在随机仿真里作为随机驱动加在状态方程上，这里两个生成器都能直接在
njit 仿真循环里调用，不跳出 Python。

白噪声无状态，每步独立，返回的是一个时间步的随机增量，量纲和状态更新一致，
直接加在状态上：

    x = RK4(fun, t, x, dt) + gaussian_white_noise(noise_intensity, dt, shape)

色噪声是 Ornstein-Uhlenbeck（OU）过程，有时间相关性，需要持有它的状态。
先用 color_noise_buffers 从稳态分布建好，再每步更新，作为加性驱动时乘 dt：

    eta = color_noise_buffers(noise_intensity, correlation_rate, shape)
    eta = gaussian_color_noise(eta, noise_intensity, dt, correlation_rate)
    x = RK4(fun, t, x, dt) + eta * dt

两者的区别：白噪声返回的是一步增量，可直接加；色噪声返回的是 OU 状态，
要乘 dt 才是一步增量。这样区分是因为 OU 状态本身需要在干净的量纲上递推，
才能保持正确的相关性和稳态方差。

噪声的统计描述
--------------
白噪声：认为不同时刻的随机力完全不相关，这只是一种近似。真正的白噪声需要
无穷大的功率，实际并不存在。时间相关函数为 δ 函数的朗之万力叫白噪声，
满足高斯分布的叫高斯白噪声：
    <Gamma(t)> = 0
    <Gamma(t) Gamma(t')> = 2 D delta(t - t')
    功率谱 S(omega) = 2 D，与 omega 无关，是平坦的白谱

色噪声：实际随机力总有一定的相关时间，具有非零相关时间的噪声叫色噪声。
常用的是相关函数为指数型的高斯色噪声，也就是 Ornstein-Uhlenbeck 过程：
    <Q(t)> = 0
    <Q(t) Q(t')> = (D / tau0) exp(-|t - t'| / tau0)
                  = D lambda exp(-lambda |t - t'|)
    tau0 是相关时间，lambda = 1 / tau0 是相关率
    当 tau0 趋于 0，相关函数退化为 2 D delta，就回到白噪声
    功率谱 S(omega) = 2 D / (1 + tau0^2 omega^2)，是罗伦兹型，
    低频平坦、高频衰减；tau0 很小且 tau0 omega 远小于 1 时，可用白噪声近似

参考文献
--------
色噪声的 Ornstein-Uhlenbeck 过程：
G. E. Uhlenbeck, L. S. Ornstein.
On the Theory of the Brownian Motion.
Physical Review, 1930, 36(5): 823-841.
DOI: 10.1103/PhysRev.36.823.

色噪声的精确积分离散，gaussian_color_noise 用的一步转移：
R. F. Fox, I. R. Gatland, R. Roy, G. Vemuri.
Fast, accurate algorithm for numerical simulation of exponentially
correlated colored noise.
Physical Review A, 1988, 38(11): 5938-5940.
DOI: 10.1103/PhysRevA.38.5938.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def gaussian_white_noise(noise_intensity, dt, shape):
    """高斯白噪声的一步随机增量，无状态，各步相互独立。

    对应随机微分方程里 sqrt(2D) dW 的离散，增量服从均值 0、方差 2D dt 的
    正态分布，直接加在状态上。

    参数
    ----
    noise_intensity : float
        噪声强度 D，越大随机扰动越强。
    dt : float
        积分步长，增量方差随步长线性增长。
    shape : int 或 tuple
        输出数组形状，整数给一维，元组给多维，和状态数组对齐。

    返回
    ----
    ndarray
        白噪声增量，形状由 shape 指定，每个元素服从 N(0, 2D dt)。
    """
    return np.random.normal(0., np.sqrt(2. * noise_intensity * dt), shape)


@njit(cache=True)
def color_noise_buffers(noise_intensity, correlation_rate, shape):
    """初始化色噪声的 OU 状态，直接从稳态分布抽样，不用额外预热。

    OU 过程 dη = -lam η dt + lam sqrt(2D) dW 的稳态方差是 D*lam，
    所以从 N(0, D*lam) 抽样，初始状态就处于稳态。

    参数
    ----
    noise_intensity : float
        噪声强度 D。
    correlation_rate : float
        相关率 lam，决定相关时间 1/lam，越大噪声变化越快。
    shape : int 或 tuple
        OU 状态数组形状，和被驱动的状态分量对齐。

    返回
    ----
    ndarray
        初始 OU 状态，每个元素服从 N(0, D*lam)。
    """
    return np.random.normal(0.,
                            np.sqrt(noise_intensity * correlation_rate), shape)


@njit(cache=True)
def gaussian_color_noise(eta, noise_intensity, dt, correlation_rate):
    """高斯色噪声的一步更新，OU 过程的精确积分离散，返回更新后的 OU 状态。

    对线性 OU 过程在一个步长内解析积分，得到精确的一步转移，离散点上没有
    离散化误差：
        eta_{n+1} = decay * eta_n + h
        decay = exp(-lam dt)
        h 服从均值 0、方差 D*lam*(1 - decay^2) 的正态分布
    任意步长都保持稳态方差 D*lam 和指数相关，不要求 lam dt 小于 1，
    也不会振荡。作为加性驱动时，一步增量是 eta * dt。

    参数
    ----
    eta : ndarray
        上一步的 OU 状态，由 color_noise_buffers 初始化或本函数返回。
    noise_intensity : float
        噪声强度 D。
    dt : float
        积分步长。
    correlation_rate : float
        相关率 lam。

    返回
    ----
    ndarray
        更新后的 OU 状态，形状与 eta 相同。
    """
    decay = np.exp(-correlation_rate * dt)
    h = np.random.normal(
        0.,
        np.sqrt(noise_intensity * correlation_rate * (1. - decay ** 2)),
        eta.shape)
    eta = decay * eta + h
    return eta
