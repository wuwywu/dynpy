# encoding: utf-8
"""同步工具。

衡量群体节点是否一起动，给两个口径不同的同步度量，按数据形态选：

    sync_factor         同步因子，基于群体平均信号和各节点信号的方差比，
                        不需要检测峰值。它有离线和在线两种用法：
        离线   sync_factor            直接吃已经存好的完整波形，一次算完
        在线   sync_factor_buffers    运行前先建累加器
               sync_factor_update     每积分一步喂当前状态，原地累加
               sync_factor_value      运行结束时取出同步因子

    calculate_kuramoto  相位同步序参量，吃峰值时间表，先在相邻峰之间插值出
                        相位，再对同一时刻各节点的相位取复数平均

两个度量的区别：

    同步因子看的是波形本身是否重合，信号振幅和相位的差异都会拉低它，
    适合直接比较存好的状态变量，或在仿真过程中边跑边累加。
    Kuramoto 序参量只看相位，不管振幅，需要先有峰值时间，
    适合刻画节律发放的锁相程度。

离线同步因子用法（波形形状 (n_node, n_time)，和 find_extrema 的输入一致）：

    chi = sync_factor(wave)

在线同步因子用法（每步的 x 是当前时刻各节点的状态向量）：

    up, down = sync_factor_buffers(n_node)
    for k in range(n_step):
        # ... 积分一步，得到当前状态向量 x ...
        sync_factor_update(x, up, down)
    chi = sync_factor_value(up, down, n_step)

Kuramoto 序参量用法（峰值时间表形状 (n_node, max_spikes)）：

    mean_kop, kop, phase, peak_id, interval = calculate_kuramoto(spike_times, dt_phase)

两个量都是越接近 1 越同步，越接近 0 越各发各的。全部是 numba 函数，
可以整段编译进仿真和分析流程里，不跳出 Python。
"""

import numpy as np
from numba import njit


@njit(cache=True)
def sync_factor(series):
    """同步因子，离线吃完整波形，衡量多条波形的同步程度，取值在 0 到 1 之间。

    定义是群体平均信号的时间方差，除以各节点信号时间方差的平均：

        chi = Var_t( mean_j x_j(t) ) / mean_j( Var_t( x_j(t) )

    分子刻画大家共同成分的起伏，分母刻画各节点自身的总起伏。
    所有节点波形重合时比值为 1，各节点波形彼此独立时比值趋近 0。

    参数
    ----
    series : ndarray, shape (n_node, n_time)
        每行一个节点的波形，节点状态或任意存好的时间序列都行，
        与 find_extrema 的输入形状一致。

    返回
    ----
    chi : float
        同步因子。完全同步给 1，完全失同步趋近 0。

    说明
    ----
    方差用有偏估计（除以总步数，ddof 为 0），和直接对波形取 var 的口径一致。
    各节点方差的平均接近 0，说明波形整体没有起伏，此时直接判为完全同步给 1，
    避免除以一个接近零的数。
    运行过程中没法一次拿到完整波形时，用 sync_factor_buffers、
    sync_factor_update、sync_factor_value 走在线累加，数学定义和本函数完全相同。
    """
    n_node, n_time = series.shape

    # 群体平均信号 F(t)，sum 沿节点轴，再除以节点数
    group_mean = series.sum(axis=0) / n_node
    var_group = group_mean.var()

    var_mean = 0.0
    for i in range(n_node):
        var_mean += series[i].var()
    var_mean /= n_node

    if abs(var_mean) < 1e-6:
        return 1.0
    return var_group / var_mean


def sync_factor_buffers(n_node):
    """在线同步因子的累加器，运行前调用一次建好，整个仿真一直留着。

    参数
    ----
    n_node : int
        节点数，down 的行数按它来。

    返回
    ----
    up : ndarray, shape (2,), dtype float64
        群体平均信号 F(t) 的两个累加量，初始全 0：
        up[0] 累加 F 的平方，up[1] 累加 F 本身。
    down : ndarray, shape (n_node, 2), dtype float64
        各节点状态的两个累加量，初始全 0：
        down[i, 0] 累加节点 i 状态的平方，down[i, 1] 累加节点 i 的状态本身。

    说明
    ----
    这两个数组由 sync_factor_update 每步原地改写，最后交给 sync_factor_value。
    不用预先知道总步数，实际步数在取值时通过 count 传入。
    """
    up = np.zeros(2, dtype=np.float64)
    down = np.zeros((n_node, 2), dtype=np.float64)
    return up, down


@njit(cache=True)
def sync_factor_update(x, up, down):
    """在线同步因子的单步更新，每积分一步喂当前时刻各节点的状态向量。

    参数
    ----
    x : ndarray, shape (n_node,)
        当前时刻各节点的状态，二变量模型的 y[:n_node] 就是它。
    up : ndarray, shape (2,)
        sync_factor_buffers 给的群体平均累加器，函数原地改写。
    down : ndarray, shape (n_node, 2)
        sync_factor_buffers 给的各节点累加器，函数原地改写。

    返回
    ----
    无返回值，up、down 原地改写。

    说明
    ----
    只做累加，不在这一步算方差，所以每步没有除法和开方，开销很小。
    F 是当前时刻各节点状态的群体平均。
    """
    n_node = x.size
    group_mean = x.sum() / n_node

    up[0] += group_mean * group_mean
    up[1] += group_mean
    for i in range(n_node):
        down[i, 0] += x[i] * x[i]
        down[i, 1] += x[i]


@njit(cache=True)
def sync_factor_value(up, down, count):
    """在线同步因子收尾，由累加器和实际步数算出同步因子。

    参数
    ----
    up : ndarray, shape (2,)
        sync_factor_update 累加完的群体平均累加器。
    down : ndarray, shape (n_node, 2)
        sync_factor_update 累加完的各节点累加器。
    count : int
        实际调用 sync_factor_update 的步数，用它把累加量转成时间平均。

    返回
    ----
    chi : float
        同步因子，取值在 0 到 1 之间，口径与离线 sync_factor 完全一致。

    说明
    ----
    方差由平方的平均减去平均的平方得到：Var = mean(x^2) - mean(x)^2。
    各节点方差的平均接近 0，说明波形整体没有起伏，直接判为完全同步给 1。
    count 为 0 时没有数据，会抛 ValueError。
    """
    if count <= 0:
        raise ValueError('count 必须是已更新的正步数，检查仿真循环是否执行')

    n_node = down.shape[0]

    # 各节点时间方差的平均，做分母
    var_mean = 0.0
    for i in range(n_node):
        mean_sq = down[i, 0] / count
        mean_val = down[i, 1] / count
        var_mean += mean_sq - mean_val * mean_val
    var_mean /= n_node

    if abs(var_mean) < 1e-6:
        return 1.0

    # 群体平均信号的时间方差，做分子
    var_group = up[0] / count - (up[1] / count) ** 2
    return var_group / var_mean


@njit(cache=True)
def calculate_kuramoto(spike_times, dt_phase, min_spike_count=0):
    """由峰值时间算 Kuramoto 序参量，衡量各节点发放节律的相位同步程度。

    每个节点相邻两个峰之间相位从 0 线性走到 2π，得到一个随时间变化的相位，
    再对同一时刻所有节点的相位取平均，模长就是序参量：
    接近 1 说明大家同相位，接近 0 说明各发各的。

    参数
    ----
    spike_times : ndarray, shape (n_node, max_spikes)
        峰值时间表，没用的位置是 np.nan。
    dt_phase : float
        相位重采样的时间步长，不是积分步长。只影响采样密度，
        不影响同步程度的判断，取值是节点周期的几十分之一就够细。
    min_spike_count : int
        有效节点至少要发这么多次才参与计算，默认 0 表示发过就参与。
        给大一点可以剔除刚开始还没进入节律的节点。

    返回
    ----
    mean_kop : float
        序参量在有效时段上的平均值。
    kuramoto : ndarray, shape (n_time,)
        有效时段上逐点的序参量。
    phase : ndarray, shape (n_node, n_time)
        各节点的相位，已经截到所有节点都已有一次发放之后的时段。
    peak_id : ndarray, shape (n_node, n_time)
        各节点当前处在第几次发放之间，已减去每行首个值，从 0 起算。
    interval : tuple
        (first_last_spk, last_first_spk)，有效时段的两个端点。
        first_last_spk 是所有节点里最晚的首峰时刻，last_first_spk 是最早的尾峰时刻，
        只有落在两者之间，每个节点才都至少走完一个完整周期。

    说明
    ----
    区间太窄或一个有效节点都没有时会抛 ValueError，说明记录时间太短或样本不够。
    时间步长取得太小会让 phase、peak_id 两个矩阵很大，按周期给。
    """
    n_node = spike_times.shape[0]

    # 首峰、尾峰直接写进定长数组，不用反射列表，少一次类型推断和临时对象
    first = np.full(n_node, np.nan)
    last = np.full(n_node, np.nan)
    for i in range(n_node):
        node_spike = spike_times[i][~np.isnan(spike_times[i])]
        if node_spike.size > min_spike_count:
            first[i] = node_spike[0]
            last[i] = node_spike[-1]

    valid = ~np.isnan(first)
    if not np.any(valid):
        raise ValueError('没有节点发够 min_spike_count 次，检查记录时长或调小它')

    first_spikes = first[valid]
    last_spikes = last[valid]

    first_last_spk = np.max(first_spikes)
    last_first_spk = np.min(last_spikes)
    if first_last_spk >= last_first_spk:
        raise ValueError('有效时间区间为空，节点之间没有共同的完整周期')

    time_start = np.min(first_spikes)
    time_end = np.max(last_spikes)
    time_vec = np.arange(time_start, time_end, dt_phase)

    phase = np.ones((n_node, len(time_vec))) * -1
    peak_id = np.ones((n_node, len(time_vec))) * -1

    for i in range(n_node):
        node_spike = spike_times[i][~np.isnan(spike_times[i])]
        for j in range(node_spike.size - 1):
            ti = max(0, np.searchsorted(time_vec, node_spike[j]))
            tf = min(len(time_vec), np.searchsorted(time_vec, node_spike[j + 1]))
            if tf > ti:
                phase[i, ti:tf] = np.linspace(0, 2 * np.pi, tf - ti)
                peak_id[i, ti:tf] = j

    idxs = np.where((time_vec > first_last_spk) & (time_vec < last_first_spk))[0]
    phase = phase[:, idxs]
    peak_id = peak_id[:, idxs]
    peak_id -= peak_id[:, :1]

    # 同一时刻各节点相位取复数平均，模长就是序参量。整列求和替代两个嵌套循环，
    # 数值与逐点累加一致，节点数大时差距更明显
    mean_complex = np.exp(1j * phase).sum(axis=0) / n_node
    kuramoto = np.abs(mean_complex)

    mean_kop = np.mean(kuramoto)
    return mean_kop, kuramoto, phase, peak_id, (first_last_spk, last_first_spk)
