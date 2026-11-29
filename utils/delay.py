# encoding: utf-8
"""延迟器。

延迟步数可以是一个整数，也可以是与变量等长的整型数组。

    buf, pos = dp.make_delay_buf(3, n_node)
    out = dp.delayer(x, buf, pos, 3)                    # 都延迟 3 步

    buf, pos = dp.make_delay_buf(np.array([1, 2, 5]), n_node)
    out = dp.delayer(x, buf, pos, np.array([1, 2, 5]))  # 各通道不同

delayer 做三件事：

    buf[pos[0]] = x                     # 当前值写进去
    out = buf[pos[0] - delays]          # 取各自延迟之前的那一行
    pos[0] = (pos[0] + 1) % 行数        # 指针绕圈，原地推进

pos 是长度为 1 的整型数组，不是整数。整数在 numba 里传进去只能靠返回值
带出来，每步都要写 out, pos = ...；装进数组就能原地推进，函数只返回 out。

延迟是一个整数时，所有通道取同一行，buf[行] 一次切片就取走整行。
延迟是数组时，各通道取不同行、不同列，切片取不出来，逐通道取值。
两种情况在同一个函数里，用 hasattr(delays, 'shape') 分开，numba
在编译期就知道该走哪一边，不会多花判断时间。

行数取 2 的幂，指针绕圈用位与代替取模。整数取模在 CPU 上要几十个周期，
位与只要一个周期，n_node 大时这一步能省一成多的时间。

行数比最大延迟多一格，因为写入和读出不能是同一行。make_delay_buf
会把行数补到不小于 max(delays)+1 的最小 2 的幂，多出来的行空着不用。

刚启动时缓冲全是 0，每个通道前 delays 次拿到的是初值，之后才是真实信号。
"""

import numpy as np
from numba import njit

INFO = {
    'name': 'delayer',
    'returns': '延迟后的值',
    'init': {'buf': 0.0, 'pos': 0},
    'init_note': 'buf、pos 用 dp.make_delay_buf(delays, n_node) 一次给出。pos 是长度 1 的整型数组，函数内部原地推进，不要再自己赋新值。',
}


@njit(cache=True)
def delayer(x, buf, pos, delays):
    """把 x 写进缓冲区，返回延迟后的值。

    参数
    ----
    x : ndarray, shape (n_node,)
        这一步的值。
    buf : ndarray, shape (2 的幂, n_node)
        缓冲区，行数由 dp.make_delay_buf 补到 2 的幂，函数内部原地改写。
    pos : ndarray, shape (1,), dtype int64
        写指针，由 dp.make_delay_buf 给出，函数内部原地加一，调用方不用管。
    delays : int 或 ndarray, shape (n_node,)
        延迟步数，也就是往前看多少步。
        整数就是所有通道统一延迟这么多步，此时走整行切片；
        整型数组长度要等于 x 的长度，每个通道各往前看自己的步数，
        可以不同，也可以是 0，此时逐通道取值。

    返回
    --------
    out : ndarray, shape (n_node,)
        延迟后的值。

    注意
    -------------
    pos 是数组，传的时候整个传进去，不要取 pos[0] 传，也不要自己再改它。
    delays 里最大的那一步必须小于 buf 的行数，超了会绕圈读到已经被覆盖的
    数据，结果错但不报错。用 make_delay_buf 分配不会错。
    delays 要给整型，浮点会一路带着浮点取模，最后当索引时报类型错误。
    buf 行数必须是 2 的幂，位与才对。自己用 np.zeros 分配行数的话，
    行数不是 2 的幂，结果会算错。
    """
    size = buf.shape[0]
    mask = size - 1
    n = x.size
    p = pos[0]
    buf[p] = x

    if hasattr(delays, 'shape'):
        rows = (p - delays) & mask
        out = np.empty(n)
        for i in range(n):
            out[i] = buf[rows[i], i]
    else:
        out = buf[(p - delays) & mask].copy()

    pos[0] = (p + 1) & mask
    return out


@njit(cache=True)
def make_delay_buf(delays, n_node):
    """给出延迟缓冲区和指针，返回 (buf, pos)。

    delays : int 或 ndarray
        整数时按 delays+1 定行数，整型数组时按 max(delays)+1 定行数，
        最后都补到不小于它的最小 2 的幂。
    n_node : int
        通道数。

    返回的 pos 是长度 1 的整型数组，所以能原地推进：

        buf, pos = make_delay_buf(delays, n_node)
        out = delayer(x, buf, pos, delays)

    本身也是 njit 函数，可以在 numba 里直接分配：

        @njit(cache=True)
        def sim(xs, delays, n_node):
            buf, pos = make_delay_buf(delays, n_node)
            outs = np.empty_like(xs)
            for k in range(xs.shape[0]):
                outs[k] = delayer(xs[k], buf, pos, delays)
            return outs

    只在准备阶段用一次，别放进每一步的循环里，否则每步都重新分配。
    """
    d = delays + np.zeros(n_node)
    rows = np.int64(np.max(d)) + 1
    size = np.int64(1)
    while size < rows:
        size *= 2
    return np.zeros((size, n_node)), np.zeros(1, np.int64)
