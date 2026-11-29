# encoding: utf-8
"""工具子包。

放与具体节点、具体耦合无关的通用件。

    delayer         延迟器，njit 函数，延迟步数可以是整数或与变量等长的整型数组
    make_delay_buf  给出延迟缓冲区和指针，也是 njit 函数

    firing_buffers      一次建好检测和记录要反复传入的五个数组
    spikes_eval          判断这一刻哪些节点刚开始发放，记录发放时刻
    record_spike_times   把发放时刻写进峰值时间表
    calculate_isi        由峰值时间算相邻峰的时间间隔
    calculate_cv         由峰值时间算节律的变异系数
    find_extrema         在波形上直接找局部峰和局部谷

    sync_factor          同步因子，离线吃完整波形，基于方差比
    sync_factor_buffers  在线同步因子的累加器，运行前建一次
    sync_factor_update   在线同步因子单步更新，每步喂当前状态
    sync_factor_value    在线同步因子收尾，运行结束取结果
    calculate_kuramoto   相位同步序参量，吃峰值时间，在 sync.py

延迟器用法，指针 pos 是长度 1 的整型数组，能原地推进，所以只接返回值：

    buf, pos = dp.make_delay_buf(3, n_node)
    out = dp.delayer(x, buf, pos, 3)

    buf, pos = dp.make_delay_buf(np.array([1, 2, 5]), n_node)
    out = dp.delayer(x, buf, pos, np.array([1, 2, 5]))

放电工具每步调用一次，检测和记录配套使用，时间在第一位。开始前先建数组：

    flag, flaglaunch, firingTime, spike_times, spike_counts = firing_buffers(n_node, max_spikes)
    for step in range(n_step):
        spikes_eval(t, y[:n_node], th_high, th_low, flag, flaglaunch, firingTime)
        record_spike_times(t, flaglaunch, spike_times, spike_counts, max_spikes)

跑完再做单节点统计和群体同步：

    isi = calculate_isi(spike_times, spike_counts, n_node)
    cv = calculate_cv(spike_times, spike_counts, n_node)
    chi = sync_factor(wave)
    mean_kop, kop, phase, peak_id, interval = calculate_kuramoto(spike_times, dt_phase)

同步因子也能在运行过程中边跑边累加，不用存完整波形：

    up, down = sync_factor_buffers(n_node)
    for step in range(n_step):
        sync_factor_update(y[:n_node], up, down)
    chi = sync_factor_value(up, down, n_step)

Lyapunov 指数衡量相邻轨道的分离速率，连续、离散、延迟系统各有入口，
延迟系统单延迟和多延迟同一套，延迟个数由 taus 长度决定：

    mle = max_lyapunov_exponent(fun, jac, x0, dt, n_forward, n_compute)
    spec = lyapunov_spectrum(fun, jac, x0, dt, n_forward, n_compute)
    mle_numerical = max_lyapunov_exponent_numerical(fun, x0, dt, n_forward, n_compute)

没有解析雅可比时用带 numerical 的入口或 numerical_jacobian，中心差分数值求。
主稳定性函数不单独设模块，把雅可比写成 Df - gamma DH 后直接调上述函数。

随机驱动，白噪声无状态，色噪声自带 OU 状态，两个都能在 njit 循环里调：

    x = RK4(fun, t, x, dt) + gaussian_white_noise(noise_intensity, dt, x.shape)
    eta = color_noise_buffers(noise_intensity, correlation_rate, x.shape)
    eta = gaussian_color_noise(eta, noise_intensity, dt, correlation_rate)
    x = RK4(fun, t, x, dt) + eta * dt

时间序列工具：

    find_crossings   序列穿过阈值的时刻，线性插值给出精确位置，过零检测也给

画图字体走子模块 dp.plotting，一个函数设好中文、英文数字和公式三类字体：

    dp.plotting.setup_plot_fonts()

检测和统计都在 numba 里，整个仿真可以一起编译：

    @njit(cache=True)
    def sim(xs, delays, n_node):
        buf, pos = make_delay_buf(delays, n_node)
        outs = np.empty_like(xs)
        for k in range(xs.shape[0]):
            outs[k] = delayer(xs[k], buf, pos, delays)
        return outs
"""

from .delay import delayer
from .delay import make_delay_buf
from .delay import INFO as DELAY_INFO

from .firing import firing_buffers
from .firing import spikes_eval
from .firing import record_spike_times
from .firing import calculate_isi
from .firing import calculate_cv
from .firing import find_extrema

from .sync import sync_factor
from .sync import sync_factor_buffers
from .sync import sync_factor_update
from .sync import sync_factor_value
from .sync import calculate_kuramoto

from .lyapunov import numerical_jacobian
from .lyapunov import max_lyapunov_exponent
from .lyapunov import lyapunov_spectrum
from .lyapunov import max_lyapunov_exponent_numerical
from .lyapunov import max_lyapunov_exponent_discrete
from .lyapunov import lyapunov_spectrum_discrete
from .lyapunov import max_lyapunov_exponent_discrete_numerical
from .lyapunov import max_lyapunov_exponent_delay
from .lyapunov import max_lyapunov_exponent_delay_discrete
from .lyapunov import max_lyapunov_exponent_delay_numerical

# 测试系统只走子模块，不把函数名提到本层，避免和 nodes 层同名 _model 混淆
from . import lyapunov_systems

# 噪声生成：白噪声无状态，色噪声用 OU 状态
from .noise import gaussian_white_noise
from .noise import color_noise_buffers
from .noise import gaussian_color_noise

# 阈值穿越点：过零检测与任意阈值，线性插值
from .crossings import find_crossings

# 统一随机种子：set_seed 一次设全 random、numpy、numba，set_seed_numba 供 njit 内调用
from .seeds import set_seed, set_seed_numba

# 绘图辅助：字体设置等，走子模块 dp.plotting
from . import plotting
