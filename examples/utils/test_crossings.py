# encoding: utf-8
"""find_crossings 示例：在带噪声的信号上找过零点和阈值穿越点，线性插值定位。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt

import dynpy as dp
dp.plotting.setup_plot_fonts()

# 一条带噪声的正弦信号，横坐标用实际时间
t = np.linspace(0., 10., 1000)
signal = np.sin(2. * np.pi * t) + 0.15 * np.random.randn(t.shape[0])

# 过零点
x_zero, y_zero, _ = dp.find_crossings(signal, 0., t)
# 阈值 0.5 的穿越点
x_thr, y_thr, _ = dp.find_crossings(signal, 0.5, t)

print('过零点数量 %d，阈值 0.5 穿越点数量 %d' % (x_zero.shape[0], x_thr.shape[0]))
print('前几个过零时刻:', np.round(x_zero[:5], 3))

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(t, signal, color='0.5', lw=0.9, label='信号')
ax.axhline(0., color='k', lw=0.7)
ax.axhline(0.5, color='tab:blue', lw=0.7, ls='--')
ax.scatter(x_zero, y_zero, color='tab:red', s=25, zorder=5, label='过零点')
ax.scatter(x_thr, y_thr, color='tab:green', s=25, marker='s',
           zorder=5, label='阈值0.5穿越点')
ax.set_xlabel('时间')
ax.set_title('find_crossings 阈值穿越检测')
ax.legend()

fig.tight_layout()
plt.show()
