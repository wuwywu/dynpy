# encoding: utf-8
"""噪声示例：白噪声与色噪声（OU），核对稳态方差和时间相关性。

白噪声返回一步增量，直接加；色噪声持有 OU 状态，用标准 OU 递推，
作为加性驱动时乘 dt。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt

import dynpy as dp
dp.plotting.setup_plot_fonts()

noise_intensity = 1.0
correlation_rate = 0.1
dt = 0.01
n_step = 30000
shape = (n_step,)

# 白噪声：一步增量，理论方差 2Ddt
white = dp.gaussian_white_noise(noise_intensity, dt, shape)

# 色噪声：初始化 OU 状态后逐步递推
eta = dp.color_noise_buffers(noise_intensity, correlation_rate, shape)
color_series = np.empty(n_step)
for k in range(n_step):
    eta = dp.gaussian_color_noise(eta, noise_intensity, dt, correlation_rate)
    color_series[k] = eta[0]

# 理论核对
print('白噪声方差 %.4f，理论 2Ddt %.4f' % (white.var(), 2 * noise_intensity * dt))
print('色噪声稳态方差 %.4f，理论 Dlam %.4f'
      % (color_series.var(), noise_intensity * correlation_rate))
print('色噪声滞后1步相关 %.4f，理论 1-lam dt %.4f'
      % (np.corrcoef(color_series[:-1], color_series[1:])[0, 1],
         1 - correlation_rate * dt))

# 自相关函数，色噪声应在相关时间 1/lam=10 附近衰减
max_lag = 300
auto_corr = np.empty(max_lag)
s = color_series - color_series.mean()
for lag in range(max_lag):
    auto_corr[lag] = (s[:n_step - lag] * s[lag:]).mean() / s.var()

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
time_axis = np.arange(500) * dt
ax[0].plot(time_axis, white[:500], color='tab:blue', lw=0.7)
ax[0].set_title('白噪声（前500步）')
ax[0].set_xlabel('时间')

ax[1].plot(time_axis, color_series[:500], color='tab:orange', lw=0.9)
ax[1].set_title('色噪声 OU（前500步）')
ax[1].set_xlabel('时间')

ax[2].plot(np.arange(max_lag) * dt, auto_corr, color='tab:green')
ax[2].axvline(1. / correlation_rate, color='r', ls='--', lw=1)
ax[2].set_title('色噪声自相关，红线为相关时间')
ax[2].set_xlabel('滞后时间')

fig.tight_layout()
plt.show()
