# encoding: utf-8
"""数值算法：四个定步长方法与一个 solve_ivp 封装。

本文件在包根目录，和 nodes/、couples/、utils/ 三层并列。算法就这一个文件，
单开一个目录里只放一份实现反而空，所以保持模块形态，导入写法是
dp.algorithms 与 dp.algorithms.RK4。

本文件分两部分
--------------
    定步长方法：Euler、Heun、RK4、discrete，用 numba 编译，适合自己写循环。
    solve 封装 ：把 scipy.integrate.solve_ivp 包一层，参数顺序与定步长方法一致。

定步长方法的统一签名
--------------------
    method(fun, t, y, dt, *args)

    fun   : 右端函数，本文件按 fun(t, y, *args) 的顺序调用。
    t     : 当前时间。
    y     : 状态数组，原地修改，同时作为返回值。
    dt    : 步长。
    *args : 透传给 fun 的其余参数。节点内核的模型参数都带默认值，
            全用默认时这里一个都不用写，要改参数时在 I_cpl 后按位置透传。

节点内核的签名是 (t, y, I_cpl, 具名参数...)，与本文件的 fun 调用顺序一致，
节点可以直接传入，不需要再套一层参数顺序，也不用构造 params 元组。

solve 的统一签名
---------------
    solve(fun, t_span, y0, *args, method='RK45', **kwargs)

    与定步长方法的区别只是把 t、dt 换成了积分区间 t_span。

用法
----
    # 全用默认参数，不传 args
    y = RK4(dp.nodes.FHN_model, 0.0, y0, 0.01)
    sol = solve(dp.nodes.FHN_model, (0., 50.), y0)

    # 要给耦合电流，或改某个模型参数，再按位置透传
    y = RK4(dp.nodes.FHN_model, 0.0, y0, 0.01, (0., 0.), 0.1)

注意
----
    1. 定步长方法是原地修改，传入的 y 会被改写，需要保留原值就先 copy。
    2. 这些方法都是 numba 编译过的，可以在另一个 @njit 函数里直接调用。
    3. Iz、ZBKE、Huber_Braun 这类刚性模型，solve 里建议 method='LSODA'，
       用默认 RK45 可能出现步长塌陷。
    4. Rulkov 是离散映射，只能用 discrete，不能交给 solve。
"""

from numba import njit
from scipy.integrate import solve_ivp

import warnings
from numba.core.errors import NumbaExperimentalFeatureWarning
warnings.filterwarnings("ignore", category=NumbaExperimentalFeatureWarning)


@njit(cache=True)
def Euler(fun, t, y, dt, *args):
    """一阶欧拉法。

    用当前点的导数直接外推一步，误差量级 O(dt^2)。
    实现最简单，精度最低，通常只用来做快速试算或对照。

    参数
    ----
    fun : 右端函数，按 fun(t, y, *args) 调用，返回与 y 同形状的导数。
    t : float
        当前时间。
    y : ndarray
        当前状态，调用后原地更新为下一步状态。
    dt : float
        步长。
    *args : 透传给 fun 的参数。模型参数全用默认时省略，要改时按位置透传。

    返回
    ----
    ndarray
        更新后的 y，与输入是同一个对象。

    示例
    ----
        y = Euler(dp.nodes.FHN_model, t, y, 0.01)
    """
    y += dt * fun(t, y, *args)
    return y


@njit(cache=True)
def Heun(fun, t, y, dt, *args):
    """二阶 Heun 法，也叫改进欧拉法。

    先用欧拉法预测终点，再对起点与终点的导数取平均，误差量级 O(dt^3)。
    比 Euler 稳，计算量只多一次函数求值，适合对精度不高的长时演化。

    参数与返回值同 Euler。

    示例
    ----
        y = Heun(dp.nodes.HR_model, t, y, 0.005)
    """
    # 起点导数
    k1 = fun(t, y, *args)

    # 欧拉预测
    y_pred = y + dt * k1

    # 终点导数
    k2 = fun(t + dt, y_pred, *args)

    # 两点导数取平均后校正
    y += 0.5 * dt * (k1 + k2)
    return y


@njit(cache=True)
def RK4(fun, t, y, dt, *args):
    """经典四阶 Runge-Kutta。

    在区间内取四个斜率加权平均，误差量级 O(dt^5)。
    定步长场景下精度与稳定性都比较均衡，是默认首选。
    每步需要四次函数求值。

    参数与返回值同 Euler。

    示例
    ----
        # 全用默认参数
        y = RK4(dp.nodes.FHN_model, t, y, 0.01)
        # 给耦合电流并改第一个模型参数
        y = RK4(dp.nodes.FHN_model, t, y, 0.01, (0., 0.), 0.1)
    """
    # 起点斜率
    k1 = fun(t, y, *args)

    # 中点斜率，用 k1 推进半步
    k2 = fun(t + dt / 2., y + (dt / 2.) * k1, *args)

    # 中点斜率，用 k2 推进半步
    k3 = fun(t + dt / 2., y + (dt / 2.) * k2, *args)

    # 终点斜率
    k4 = fun(t + dt, y + dt * k3, *args)

    # 四点斜率按 1:2:2:1 加权
    y += (dt / 6.) * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


@njit(cache=True)
def discrete(fun, t, y, dt=1, *args):
    """离散映射的步进。

    直接把 fun 的返回值覆盖到 y，dt 不参与计算。
    适用于 Rulkov 这类迭代映射模型，映射本身就是一步到下一步的规则。

    参数与返回值同 Euler，dt 仅为保持接口一致而保留。

    示例
    ----
        y = discrete(dp.nodes.Rulkov_model, k, y, 1.0)
    """
    y[:] = fun(t, y, *args)
    return y


def solve(fun, t_span, y0, *args, method='RK45', **kwargs):
    """用 scipy.integrate.solve_ivp 积分一段轨迹。

    自适应步长积分器，调用方式与上面的定步长方法对齐，
    区别只是把 t、dt 换成了积分区间 t_span。

    参数
    ----
    fun : callable
        右端函数，签名 (t, y, I_cpl, 具名参数...)，可直接传节点内核。
    t_span : tuple
        积分区间 (t0, t1)。反向积分就写 (t1, t0)。
    y0 : ndarray
        初始状态，一维展平。长度是 n_vars * n_node，n_node 是节点数。
    *args : 透传给 fun 的其余参数。
        1. 不传：内核使用自带的默认参数。
        2. 要给耦合电流或改参数时按位置透传，与 RK4 的调用位置对应，
           例如 solve(f, t_span, y0, (0., 0.), 0.1)。
        想只改参数而耦合电流保持零，就显式传一个零元组占位。
    method : str
        积分方法，默认 RK45。各选项的适用场景：
        RK45   : 显式四(五)阶 Runge-Kutta。非刚性模型的默认选择，精度与速度均衡。
        RK23   : 显式二(三)阶。精度低但每步便宜，适合快速试算和画草图。
        DOP853 : 显式八阶。非刚性模型要长时间高精度轨迹时用，每步求值多但步子大。
        Radau  : 隐式五阶。刚性模型，精度高，每步要解线性方程组。
        BDF    : 隐式变阶。刚性模型，比 Radau 省内存，长时间刚性演化常用。
        LSODA  : 自动在非刚性与刚性算法之间切换。刚性问题最省心的选择，
                 Iz、ZBKE、Huber_Braun 建议直接用这个。
    **kwargs : 其余参数原样透传给 solve_ivp，常用项如下。
        rtol : 相对容差，默认 1e-3。轨迹精度主要由它决定，高精度可设 1e-10。
        atol : 绝对容差，默认 1e-6。状态量接近零时由它起主导作用。
        t_eval : 输出时刻的数组。给了它，sol.t 就是这些时刻；
                 不给则输出求解器内部实际走过的步点，步长不均匀。
        max_step : 最大步长。想均匀加密输出，或担心跳过快速放电事件时用。
        first_step : 初始步长。刚性模型启动困难时报“步长太小”，可以给个小值。
        dense_output : 设为 True 后用 sol.sol(t) 在任意时刻插值，返回该时刻状态。
        events : 事件函数或事件列表，用来检测阈值穿越，例如放电时刻。
        jac : 雅可比矩阵。Radau、BDF 传入可加速，不传则内部数值近似。
        vectorized : 设为 True 表示 fun 支持 (n, m) 批量输入，一般不用开。
        args : 不要通过关键字传，本封装的 *args 已经占用透传位置。

    返回
    ----
    OdeSolution
        scipy 的结果对象，常用字段：
        sol.t         时间点，形状 (n_points,)
        sol.y         状态轨迹，形状 (n_vars, n_points)，分量顺序与节点 y 一致
        sol.success   是否成功到达终点
        sol.message   结束原因说明
        sol.nfev      函数求值次数
        sol.sol       仅在 dense_output=True 时可用，是插值函数
        失败时 sol.y 只包含已经算出的部分，用 sol.message 判断原因，
        常见的失败原因是“步长小于浮点间距”，换 LSODA 或加大 max_step 可缓解。

    示例
    ----
        # 全用默认参数
        sol = solve(dp.nodes.FHN_model, (0., 50.), y0)

        # 指定耦合电流并改一个参数，换高精度积分器
        sol = solve(dp.nodes.FHN_model, (0., 50.), y0, (10., 0.), 0.1, method='DOP853')

        # 刚性模型
        sol = solve(dp.nodes.ZBKE_model, (0., 50.), np.array([0.5, 0.5]), method='LSODA')

        # 只在指定时刻取点，方便画图对齐
        sol = solve(dp.nodes.FHN_model, (0., 50.), y0, t_eval=np.linspace(0, 50, 501))

        # 要任意时刻插值
        sol = solve(dp.nodes.FHN_model, (0., 50.), y0, dense_output=True)
        y_at_10 = sol.sol(10.)

    注意
    ----
        solve 是纯 Python 函数，不能在 @njit 函数内部调用。
        需要整体放进 numba 循环时，用上面的 Euler、Heun、RK4。
    """
    if args:
        return solve_ivp(fun, t_span, y0, args=args, method=method, **kwargs)
    return solve_ivp(fun, t_span, y0, method=method, **kwargs)
