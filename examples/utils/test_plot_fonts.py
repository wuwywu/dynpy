# encoding: utf-8
"""字体设置示例：中文、英文、公式任意混用。

setup_plot_fonts 后，中文用中文字体、英文用 Times、公式用 STIX，
公式变量保持真正斜体。无论写在同一文本还是分开，都正常显示。
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt

import dynpy as dp

x = np.linspace(0., 2. * np.pi, 200)
y = np.sin(x)

# 1. 默认 stix：中文、英文、公式写在同一文本，斜体粗体花体
fonts = dp.plotting.setup_plot_fonts()
print('英文数字字体:', fonts['english_font'])
print('中文字体:', fonts['chinese_font'])
print('公式字体:', fonts['math_font'])
fig1, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(x, y)
ax1.set_title(r'默认 Default：周期 $T=2\pi$，斜体 $x$，粗体 $\mathbf{b}$，花体 $\mathcal{L}$')
ax1.set_xlabel(r'时间 Time $t$ (ms)，求和 $\sum_{i=1}^{N}x_i$')
ax1.set_ylabel(r'幅值 amplitude $\sin(t)$')
fig1.tight_layout()

# 2. 复杂公式与中文混排
fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(x, y)
ax2.set_title(r'同步因子 $\chi=\frac{\sigma^2[\langle x\rangle]}{\langle\sigma^2[x]\rangle}$ 与峰值')
ax2.set_xlabel(r'时间 $t$ (ms)，耦合 $\alpha+\beta$')
ax2.set_ylabel(r'膜电位 $\dot{x}=f(x)+\sqrt{2D}\,\xi$')
fig2.tight_layout()

# 3. 公式字体换成 Computer Modern
fonts = dp.plotting.setup_plot_fonts(math_font='cm')
print('英文数字字体:', fonts['english_font'])
print('中文字体:', fonts['chinese_font'])
print('公式字体:', fonts['math_font'])
fig3, ax3 = plt.subplots(figsize=(7, 4))
ax3.plot(x, y)
ax3.set_title(r'CM 公式：周期 $T=2\pi$，中文 Chinese')
ax3.set_xlabel(r'时间 Time $t$')
fig3.tight_layout()

# 4. 纯英文，关闭中文回退
fonts = dp.plotting.setup_plot_fonts(chinese_font=[])
print('英文数字字体:', fonts['english_font'])
print('中文字体:', fonts['chinese_font'])
print('公式字体:', fonts['math_font'])
fig4, ax4 = plt.subplots(figsize=(6, 4))
ax4.plot(x, y)
ax4.set_title(r'English only: period $T=2\pi$')
ax4.set_xlabel(r'Time $t$')
fig4.tight_layout()

print('中文、英文、公式各用各的字体，公式变量真正斜体')
plt.show()
