# encoding: utf-8
"""统一随机种子。

普通入口 set_seed 一次管住所有可设种子的随机源，脚本开头调一次就全部可复现。
每个随机源一个独立小块，后续要加新的随机源，照着加一块即可。

需要在 njit 函数内部设种子时，用编译件 set_seed_numba，
它只能碰到 numba 自己的生成器，标准库 random 进不了 numba。

脚本开头的标准用法：

    dp.set_seed(42)
"""

import random as pyrandom

import numpy as np
from numba import njit


def set_seed(seed):
    """设随机种子，一次重置所有可控制的随机源，脚本开头调一次就全部可复现。

    参数
    ----
    seed : int
        随机种子，非负整数，0 也是合法种子，不是"不设种子"。

    返回
    ----
    int
        实际生效的种子，原样返回，方便写进日志或结果记录。

    说明
    ----
    各随机源状态互相独立，下面逐个设，新增随机源时在对应位置加一块。
    现在控制标准库 random 和 numpy 两个 Python 层随机源，
    numba 内部生成器也一并设上，保证 njit 造图和仿真可复现。
    """
    # 标准库 random
    pyrandom.seed(seed)

    # numpy 全局生成器，scipy 的随机调用也走它
    np.random.seed(seed)

    # numba 内部生成器，只能在 njit 里设，复用下面的编译件
    set_seed_numba(seed)

    return seed


@njit(cache=True)
def set_seed_numba(seed):
    """设 numba 内部的随机种子，脚本开头和 njit 函数里都能调。

    参数
    ----
    seed : int
        随机种子，非负整数，0 也是合法种子。

    返回
    ----
    int
        实际生效的种子，原样返回。

    说明
    ----
    numba 无法调用标准库 random，实测报 UnsupportedBytecodeError，
    所以本函数只能设 numba 自己的生成器。要同时设标准库 random 和 numpy，
    用普通入口 set_seed。prange 并行时每个线程的随机状态互相独立，
    需要在并行区域内分别设种子。
    """
    np.random.seed(seed)
    return seed
