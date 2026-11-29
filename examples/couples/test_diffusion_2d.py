# encoding: utf-8
"""diffusion_2d 示例：30x30 个 FHN 节点铺在网格上，中心触发一个扰动后向外扩散"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np
import matplotlib.pyplot as plt
import dynpy as dp

dp.plotting.setup_plot_fonts()

nx, ny = 100, 100
n_node = nx * ny

node = dp.nodes.FHN.INFO['FHN_model']
cpl = dp.couples.diffusion_2d.INFO
# 扩散只有一个参数 D，和函数签名同名同默认值，统一从 params 字典取
D = cpl['params']['D']

# 默认参数下 I_ext = 1 是自激振荡，整个网格会一起放电，看不出扩散。
# 这里把 I_ext 调成 0，节点落在静息点 v = -1.2，变成激发态介质，
# 中心抬高一块才会像波一样传出去。
prm = dict(node['params'])
prm['I_ext'] = 0.0
v_rest = -1.2
w_rest = (v_rest + prm['c']) / prm['b']

# 行、列索引各留一维，靠广播算平方距离，不用铺两张网格
row = np.arange(nx)[:, None]
col = np.arange(ny)[None, :]
r2 = (row - (nx - 1) / 2) ** 2 + (col - (ny - 1) / 2) ** 2
v0 = v_rest + 1.8 * np.exp(-r2 / 9.0)
y = np.r_[v0.ravel(), np.full(n_node, w_rest)]

dt = 0.1
steps = 400
snaps = [0, 40, 100, 300]
frames = np.empty((len(snaps), nx, ny))
frame_index = {k: i for i, k in enumerate(snaps)}
t = 0.
for k in range(steps):
    I = dp.diffusion_2d_no_flow4(t, y[:n_node], nx, ny, D)
    # 按签名顺序位置透传，I_ext 用改过的 0，其余 a,b,c 保持 INFO 里的值
    y = dp.RK4(dp.FHN_model, t, y, dt, (I, 0.),
                prm['a'], prm['b'], prm['c'], prm['I_ext'])
    if k in frame_index:
        frames[frame_index[k]] = y[:n_node].reshape(nx, ny)
    t += dt

# 无流边界的扩散项总和为零
I_sum = float(dp.diffusion_2d_no_flow4(0., y[:n_node], nx, ny, D).sum())
print(f'diffusion_2d_no_flow4: D = {D:g}，v 范围 {y[:n_node].min():.3f} 到 {y[:n_node].max():.3f}，'
      f'末刻扩散项总和 {I_sum:.2e}')

# 四张快照并排，共用一套色标。constrained_layout 会把色标的位置算进去，
# 不会和子图挤在一起；nearest 保留格点边界，30x30 不会被插值糊成一片。
# 色标上限要盖住放电峰值，只到初值附近的话中心会整片饱和成黄色。
vmin, vmax = v_rest - 0.1, v_rest + 3.0
fig, axes = plt.subplots(2, 2, figsize=(7, 6.2), constrained_layout=True,
                         sharex=True, sharey=True)
for ax, k, f in zip(axes.ravel(), snaps, frames):
    im = ax.imshow(f, cmap='viridis', origin='lower', interpolation='nearest',
                   extent=(0, ny, 0, nx), vmin=vmin, vmax=vmax)
    ax.set_title('第 %d 步，t = %.1f' % (k, k * dt), fontsize=10)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=0.65, pad=0.02, label='膜电位 v')
fig.suptitle('二维扩散，D = %.2f，无流边界' % D, fontsize=11)
plt.show()
