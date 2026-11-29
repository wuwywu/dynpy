# encoding: utf-8
"""放电工具。

放电相关的计算分两步，先检测，再统计：

    检测   spikes_eval          看这一刻膜电位是否刚跨过上阈值，给出"刚开始发放"的标志
           record_spike_times   把刚开始发放的时刻写进峰值时间表

    统计   calculate_isi        峰值时间两两相减，得到各节点相邻峰的时间间隔
           calculate_cv         间隔的标准差除以平均值，给出节律的规则程度

    find_extrema                不对阈值，直接在波形上找局部峰和局部谷

群体之间的同步度量不放在这里，统一在 sync.py：
波形同步用 sync_factor，相位同步用 calculate_kuramoto。

开始前用 firing_buffers 一次把要反复传入的数组全部建好，不用自己逐个 np.zeros：

    flag, flaglaunch, firingTime, spike_times, spike_counts = firing_buffers(n_node, max_spikes)

时间参数 t 都在第一位，与节点内核、耦合函数一致。一条完整用法，每积分一步调用一次：

    for step in range(n_step):
        # ... 积分一步，得到 y ...
        spikes_eval(t, y[:n_node], th_high, th_low, flag, flaglaunch, firingTime)
        record_spike_times(t, flaglaunch, spike_times, spike_counts, max_spikes)

跑完以后：

    isi = calculate_isi(spike_times, spike_counts, n_node)
    cv = calculate_cv(spike_times, spike_counts, n_node)

spikes_eval 只判断和记录，不改膜电位。需要发放后复位状态的模型（Izhikevich 这类）
用节点层自己的事件函数，见 dp.nodes.Iz.spikes_eval_Iz。

检测和统计都是 numba 函数，可以整段编译进仿真循环里，不跳出 Python。
firing_buffers 只在开始时调用一次做内存分配，用普通函数即可，不需要 JIT。
"""

import numpy as np
from numba import njit


def firing_buffers(n_node, max_spikes):
    """一次创建放电检测和峰值时间记录需要的全部数组，按正确的形状和类型建好。

    参数
    ----
    n_node : int
        节点数，所有一维数组的长度都按它来。
    max_spikes : int
        每个节点最多记多少次发放，峰值时间表的列数按它来，
        给少了会截断尾部，按预计的最大发放次数给。

    返回
    ----
    flag : ndarray, shape (n_node,), dtype int64
        每个节点是否处在一次发放中，初始全 0。
    flaglaunch : ndarray, shape (n_node,), dtype int64
        每个节点这一步是否刚开始发放，初始全 0。
    firingTime : ndarray, shape (n_node,), dtype float64
        每个节点最近一次开始发放的时刻，初始全 0。
    spike_times : ndarray, shape (n_node, max_spikes), dtype float64
        峰值时间表，初始用 np.nan 填满，无效位靠它识别。
    spike_counts : ndarray, shape (n_node,), dtype int64
        每个节点已经记了几次，初始全 0。

    说明
    ----
    这五个数组要在整个仿真里一直留着，每步传同一份，状态才连贯。
    只做检测不记时间时，后面两个数组可以不传给 record_spike_times，
    但用本函数一起建好也不影响，留着备用即可。
    """
    flag = np.zeros(n_node, dtype=np.int64)
    flaglaunch = np.zeros(n_node, dtype=np.int64)
    firingTime = np.zeros(n_node, dtype=np.float64)
    spike_times = np.full((n_node, max_spikes), np.nan, dtype=np.float64)
    spike_counts = np.zeros(n_node, dtype=np.int64)
    return flag, flaglaunch, firingTime, spike_times, spike_counts


@njit(cache=True)
def spikes_eval(t, mem_potential, th_high, th_low, flag, flaglaunch, firingTime):
    """判断这一刻哪些节点刚开始发放，并记录发放时刻。

    用滞回判定：膜电位升过 th_high 时算一次发放开始，降到 th_low 以下才解除，
    中间这一段不会重复触发。所以两个阈值要留出间隔，防止噪声抖动造成重复计数。

    参数
    ----
    t : float
        此刻的时间，开始发放的节点把它记进 firingTime。
    mem_potential : ndarray, shape (n_node,)
        此刻的膜电位，二变量模型的 y[:n_node] 就是它。
    th_high : float
        高阈值，膜电位超过它算一次发放开始。
    th_low : float
        低阈值，膜电位低于它才允许下一次发放。
    flag : ndarray, shape (n_node,), dtype int64
        每个节点当前是否处在一次发放中，1 表示是。函数原地改写。
    flaglaunch : ndarray, shape (n_node,), dtype int64
        每个节点这一步是否刚开始发放，1 表示是。函数每步先清零再写。
        这是给 record_spike_times 和耦合函数的输入。
    firingTime : ndarray, shape (n_node,)
        每个节点最近一次开始发放的时刻，函数原地改写。

    返回
    ----
    无返回值，flag、flaglaunch、firingTime 都是原地改写。

    注意
    ----
    只做判定和记录，不动 mem_potential。需要复位状态的模型要另调自己的事件函数。
    flag 和 flaglaunch 必须由调用方一直留着，每次传同一份数组，状态才连贯。
    实现是逐节点单循环，不产生临时数组，每步调用也没有分配开销，
    比 np.where 加花式索引的写法快数倍，结果完全一致。
    """
    n_node = mem_potential.size
    for i in range(n_node):
        flaglaunch[i] = 0
        if mem_potential[i] > th_high:
            if flag[i] == 0:
                flag[i] = 1
                flaglaunch[i] = 1
                firingTime[i] = t
        elif mem_potential[i] < th_low:
            if flag[i] == 1:
                flag[i] = 0


@njit(cache=True)
def record_spike_times(t, flaglaunch, spike_times, spike_counts, max_spikes):
    """把这一步开始发放的时刻写进峰值时间表。

    参数
    ----
    t : float
        此刻的时间。
    flaglaunch : ndarray, shape (n_node,)
        spikes_eval 给出的发放开始标志，非零表示这一步开始发放。
    spike_times : ndarray, shape (n_node, max_spikes)
        峰值时间表，函数原地写入。每行一个节点，放它的各次发放时刻。
    spike_counts : ndarray, shape (n_node,), dtype int64
        每个节点已经记了几次，函数原地加一。
    max_spikes : int
        每个节点最多记多少次，写满以后本节点后续的峰不再记，
        所以取值要按预计的最大发放次数给，给少了会截断尾部。

    返回
    ----
    无返回值，spike_times 和 spike_counts 原地改写。

    说明
    ----
    时间表没用到的位置保持初始值，一般先用 np.nan 填满，
    calculate_isi、calculate_cv 都按 np.nan 识别无效位。
    """
    n_node = flaglaunch.shape[0]
    for i in range(n_node):
        if flaglaunch[i] != 0 and spike_counts[i] < max_spikes:
            spike_times[i, spike_counts[i]] = t
            spike_counts[i] += 1


@njit(cache=True)
def calculate_isi(spike_times, spike_counts, n_node):
    """由峰值时间算各节点的 ISI，也就是相邻两次发放的时间间隔。

    参数
    ----
    spike_times : ndarray, shape (n_node, max_spikes)
        峰值时间表，没用的位置是 np.nan。
    spike_counts : ndarray, shape (n_node,), dtype int64
        各节点已经记了多少次。
    n_node : int
        节点数，等于 spike_times 的行数。

    返回
    ----
    isi_array : ndarray, shape (n_node, n_isi)
        每行该节点的间隔序列，左对齐；该节点间隔不够时右边填 np.nan。
        n_isi 取所有节点里最多的间隔数，最多的是 count - 1。
        所有节点都不到两次发放时，列数为 0，返回形状为 (n_node, 0) 的空表。

    说明
    ----
    只发过一次或一次没发的节点，整行都是 np.nan，统计时要跳过。
    """
    isi_counts = np.maximum(spike_counts - 1, 0)
    max_valid_isi_count = np.max(isi_counts)

    isi_array = np.full((n_node, max_valid_isi_count), np.nan)
    for i in range(n_node):
        count = spike_counts[i]
        if count > 1:
            isi = np.diff(spike_times[i, :count])
            isi_array[i, :isi.size] = isi
    return isi_array


@njit(cache=True)
def calculate_cv(spike_times, spike_counts, n_node):
    """由峰值时间算各节点的 CV，也就是 ISI 的标准差除以平均值。

    参数
    ----
    spike_times : ndarray, shape (n_node, max_spikes)
        峰值时间表，没用的位置是 np.nan。
    spike_counts : ndarray, shape (n_node,), dtype int64
        各节点已经记了多少次。
    n_node : int
        节点数，等于 spike_times 的行数。

    返回
    ----
    cv_array : ndarray, shape (n_node,)
        每个节点的 CV。

    说明
    ----
    CV 越小越接近规则发放，越大越不规则，0 表示完全等间隔。
    发放不足两次的节点给 np.nan，平均间隔恰好为 0 的给 0。
    """
    cv_array = np.full(n_node, np.nan)
    for i in range(n_node):
        count = spike_counts[i]
        if count > 1:
            sum_isi = 0.0
            sum_isi_sq = 0.0
            for j in range(count - 1):
                isi = spike_times[i, j + 1] - spike_times[i, j]
                sum_isi += isi
                sum_isi_sq += isi * isi
            mean_isi = sum_isi / (count - 1)
            var_isi = sum_isi_sq / (count - 1) - mean_isi * mean_isi
            var_isi = np.abs(var_isi)
            std_isi = np.sqrt(var_isi)

            if mean_isi != 0:
                cv_array[i] = std_isi / mean_isi
            else:
                cv_array[i] = 0
    return cv_array


@njit(cache=True)
def find_extrema(series):
    """在多条波形上找局部峰和局部谷，返回对齐到统一长度的数组。

    峰的定义是比左右相邻两点都高，谷的定义是比左右相邻两点都低，
    首尾两点没有两侧邻居，不参与判断。

    参数
    ----
    series : ndarray, shape (n_node, n_time)
        每行一条波形，节点状态或任意时间序列都行。

    返回
    ----
    peak_values : ndarray, shape (n_node, n_peak)
        每行该波形的局部峰值，左对齐，不够的填 np.nan。
    peak_indices : ndarray, shape (n_node, n_peak), dtype int64
        局部峰所在的时间下标，左对齐，不够的填 -1。
    trough_values : ndarray, shape (n_node, n_trough)
        每行该波形的局部谷值，左对齐，不够的填 np.nan。
    trough_indices : ndarray, shape (n_node, n_trough), dtype int64
        局部谷所在的时间下标，左对齐，不够的填 -1。

    说明
    ----
    四个数组的列数各自由所有波形里最多的那一个决定，不是同一个数。
    下标是整数，-1 表示该位置没有峰或谷，可以直接拿去索引，不用再转类型。
    这里是纯波形处理，不看阈值，和 spikes_eval 的滞回判定不是一回事：
    阈值法找的是发放事件，这里找的是局部转折点。
    """
    n_node, n_time = series.shape

    # 逐点标记局部峰和局部谷，首尾两点不参与
    is_peak = np.zeros((n_node, n_time), dtype=np.uint8)
    is_trough = np.zeros((n_node, n_time), dtype=np.uint8)
    for i in range(n_node):
        row = series[i]
        for j in range(1, n_time - 1):
            if row[j] > row[j - 1] and row[j] > row[j + 1]:
                is_peak[i, j] = 1
            if row[j] < row[j - 1] and row[j] < row[j + 1]:
                is_trough[i, j] = 1

    # 统计每行峰谷数，定出对齐数组的列数
    n_peak = np.zeros(n_node, dtype=np.int64)
    n_trough = np.zeros(n_node, dtype=np.int64)
    max_peak = 0
    max_trough = 0
    for i in range(n_node):
        cp = 0
        ct = 0
        for j in range(n_time):
            cp += is_peak[i, j]
            ct += is_trough[i, j]
        n_peak[i], n_trough[i] = cp, ct
        if cp > max_peak:
            max_peak = cp
        if ct > max_trough:
            max_trough = ct

    peak_values = np.full((n_node, max_peak), np.nan)
    peak_indices = np.full((n_node, max_peak), -1, dtype=np.int64)
    trough_values = np.full((n_node, max_trough), np.nan)
    trough_indices = np.full((n_node, max_trough), -1, dtype=np.int64)

    # 按标记位置填回，峰谷值与下标各自左对齐
    for i in range(n_node):
        kp = 0
        kt = 0
        for j in range(n_time):
            if is_peak[i, j]:
                peak_values[i, kp] = series[i, j]
                peak_indices[i, kp] = j
                kp += 1
            if is_trough[i, j]:
                trough_values[i, kt] = series[i, j]
                trough_indices[i, kt] = j
                kt += 1

    return (peak_values, peak_indices, trough_values, trough_indices)
