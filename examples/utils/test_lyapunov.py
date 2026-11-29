# encoding: utf-8
"""Lyapunov 指数示例：连续 Lorenz、离散 logistic、单延迟和多延迟系统，
并演示主稳定性函数（MSF）扫描。MSF 不单独设函数，用含 gamma 的雅可比调标准入口。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import warnings
from numba import njit, prange
from numba import NumbaExperimentalFeatureWarning

# numba 把函数当参数传递依赖一等函数实验特性，会刷无害警告，这里统一静音
warnings.filterwarnings('ignore', category=NumbaExperimentalFeatureWarning)
import dynpy as dp
from dynpy.utils import lyapunov_systems as ls

dp.plotting.setup_plot_fonts()


# ============================== 连续系统：Lorenz ==============================
# 测试系统在 dp.lyapunov_systems 里已经写好，直接引用，不再重写一遍
lorenz, lorenz_jac = ls.lorenz, ls.lorenz_jac


x0 = np.array([1.5, -1.5, 20.])
sigma, rho, beta = 10., 28., 8. / 3.
dt = 0.01
n_forward, n_compute = 10000, 30000

mle = dp.max_lyapunov_exponent(lorenz, lorenz_jac, x0, dt,
                               n_forward, n_compute, sigma, rho, beta)
spectrum = dp.lyapunov_spectrum(lorenz, lorenz_jac, x0, dt,
                                n_forward, n_compute, sigma, rho, beta)
mle_numerical = dp.max_lyapunov_exponent_numerical(lorenz, x0, dt, n_forward, n_compute,
                                     1e-6, sigma, rho, beta)

# 积分一条轨迹画吸引子
traj = np.empty((20000, 3))
x = x0.copy()
for k in range(20000):
    t = k * dt
    x = dp.RK4(lorenz, t, x, dt, sigma, rho, beta)
    traj[k] = x


# ============================== 离散映射：logistic ==============================
logmap, logjac = ls.logistic_map, ls.logistic_jac


log_mle = dp.max_lyapunov_exponent_discrete(logmap, logjac,
                                            np.array([0.2]), 5000, 100000, 4.0)
log_mle_numerical = dp.max_lyapunov_exponent_discrete_numerical(logmap, np.array([0.2]),
                                                 5000, 100000, 1e-6, 4.0)


# ============================== 单延迟：Mackey-Glass ==============================
mackey_glass, mackey_glass_jac = ls.mackey_glass, ls.mackey_glass_jac


mg_mle = dp.max_lyapunov_exponent_delay(mackey_glass, mackey_glass_jac,
                                        np.array([0.9]), np.array([23.0]),
                                        0.01, 20000, 50000, 0.2, 0.1, 10)


# ============================== 多延迟：两根延迟线 ==============================
@njit(cache=True)
def multi_delay(t, x, x_delayed, a, b, c):
    r = np.empty_like(x)
    r[0] = -a * x[0] + b * x_delayed[0, 0] + c * x_delayed[1, 0]
    return r


@njit(cache=True)
def multi_delay_jac(t, x, x_delayed, a, b, c):
    J = np.zeros((1, 1))
    J_delayed = np.zeros((2, 1, 1))
    J[0, 0] = -a
    J_delayed[0, 0, 0] = b
    J_delayed[1, 0, 0] = c
    return J, J_delayed


multi_mle = dp.max_lyapunov_exponent_delay(multi_delay, multi_delay_jac,
                                           np.array([0.5]),
                                           np.array([5.0, 11.0]),
                                           0.01, 5000, 30000, 0.1, 0.05, 0.02)


# ============================== MSF 扫描：gamma 从 0 到 30 ==============================
# MSF 时右端函数和雅可比都接 gamma，右端函数里不使用它，保证两者签名一致
@njit(cache=True)
def lorenz_msf(t, x, gamma, sigma, rho, beta):
    r = np.empty_like(x)
    r[0] = sigma * (x[1] - x[0])
    r[1] = x[0] * (rho - x[2]) - x[1]
    r[2] = x[0] * x[1] - beta * x[2]
    return r


@njit(cache=True)
def msf_jac(t, x, gamma, sigma, rho, beta):
    # 节点自身雅可比 Df
    Df = np.zeros((3, 3))
    Df[0, 0], Df[0, 1] = -sigma, sigma
    Df[1, 0], Df[1, 1], Df[1, 2] = rho - x[2], -1., -x[0]
    Df[2, 0], Df[2, 1], Df[2, 2] = x[1], x[0], -beta
    # 耦合函数雅可比 DH，只取 x 分量到 x 分量
    DH = np.zeros((3, 3))
    DH[0, 0] = 1.
    return Df - gamma * DH


gamma_list = np.linspace(0., 30., 20)


@njit(parallel=True, cache=True)
def run_msf(gamma_list):
    """多个 gamma 并行跑，prange 把每个 gamma 分到独立线程，返回 MSF 曲线。

    每次迭代的状态和切向量都在 max_lyapunov_exponent 内部分配，
    线程之间不共享可写状态，所以没有数据竞争，可以安全并行。
    """
    msf_curve = np.empty(gamma_list.size)
    for i in prange(gamma_list.size):
        msf_curve[i] = dp.max_lyapunov_exponent(lorenz_msf, msf_jac, x0, dt,
                                                5000, 10000,
                                                gamma_list[i], sigma, rho, beta)
    return msf_curve


msf_curve = run_msf(gamma_list)


print('Lorenz 最大 LE 解析 %.4f，数值雅可比 %.4f，公认约 0.906' % (mle, mle_numerical))
print('Lorenz 全谱', np.round(spectrum, 4), ' 三者之和等于散度 %.4f' % spectrum.sum())
print('logistic r=4 最大 LE 解析 %.4f，数值 %.4f，等于 ln2 %.4f'
      % (log_mle, log_mle_numerical, np.log(2)))
print('Mackey-Glass 单延迟 MLE %.4f' % mg_mle)
print('两延迟线性系统 MLE %.4f' % multi_mle)


fig, ax = plt.subplots(1, 3, figsize=(13, 4))
ax[0].plot(traj[:, 0], traj[:, 2], lw=0.4, color='tab:blue')
ax[0].set_xlabel('x')
ax[0].set_ylabel('z')
ax[0].set_title('Lorenz 吸引子，最大 LE %.3f' % mle)

ax[1].bar(np.arange(3), spectrum, color='tab:orange', alpha=0.8)
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_xlabel('第几个指数')
ax[1].set_ylabel('Lyapunov 指数')
ax[1].set_title('Lorenz 全谱')

ax[2].plot(gamma_list, msf_curve, '-o', ms=3, color='tab:red')
ax[2].axhline(0, color='k', ls='--', lw=0.8)
ax[2].set_xlabel('gamma')
ax[2].set_ylabel('最大横向 LE')
ax[2].set_title('主稳定性函数，负值区间可稳定同步')

fig.tight_layout()
plt.show()
