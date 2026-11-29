# encoding: utf-8
"""阈值穿越点检测工具。

对一维序列找它穿过指定阈值的位置，和具体节点、耦合无关。

    find_crossings    找序列穿过阈值的位置，用线性插值给出精确穿越点

find_crossings 可以用来找过零点，也能用来定位主稳定性函数的阈值穿越点。
"""

import numpy as np


def find_crossings(signal, threshold=0., x=None):
    """找序列穿过阈值的位置，在相邻采样点之间做线性插值。

    相邻两点落在阈值两侧时判定为一次穿越，再用线性插值算出穿越点的精确
    横坐标，而不是只给采样点索引。

    参数
    ----
    signal : array_like, 一维
        待检测的序列。
    threshold : float
        穿越阈值，默认 0，即过零检测。
    x : array_like, 一维，可选
        每个采样点对应的横坐标，长度要和 signal 相同。
        不传时用 0, 1, 2, ..., len(signal)-1。

    返回
    ----
    x_cross : ndarray, 一维
        所有穿越点的横坐标，由线性插值得到。
    y_cross : ndarray, 一维
        穿越点的纵坐标，恒等于 threshold。
    left_index : ndarray, 一维, int
        每个穿越点所在区间的左端索引 i，表示该点位于 x[i] 与 x[i+1] 之间。
    """
    signal = np.asarray(signal, dtype=float)

    if x is None:
        x = np.arange(signal.shape[0], dtype=float)
    else:
        x = np.asarray(x, dtype=float)
        if x.shape != signal.shape:
            raise ValueError('x 和 signal 的长度必须相同')

    if signal.shape[0] < 2:
        return (np.array([]), np.array([]),
                np.array([], dtype=np.int64))

    deviation = signal - threshold
    # 符号位异或：相邻两点符号不同即一次穿越，只看符号位不做乘法，
    # 比乘积判断快，也避免大数相乘溢出
    mask = np.signbit(deviation[:-1]) ^ np.signbit(deviation[1:])
    left_index = np.where(mask)[0]

    if left_index.shape[0] == 0:
        return (np.array([]), np.array([]),
                np.array([], dtype=np.int64))

    x_left = x[left_index]
    x_right = x[left_index + 1]
    y_left = signal[left_index]
    y_right = signal[left_index + 1]

    # 线性插值求穿越点横坐标
    x_cross = (x_left
               + (x_right - x_left) * (threshold - y_left)
               / (y_right - y_left))
    y_cross = np.full(left_index.shape[0], threshold)

    return x_cross, y_cross, left_index
