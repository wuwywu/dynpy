# encoding: utf-8
"""耦合子包。

每个文件一种耦合，文件名与耦合名对应。全部用稀疏写法，不构造 n_node x n_node 稠密矩阵。
函数签名统一为 t 在前，模型参数直接写在签名上并各自带默认值，与节点内核的用法一致：

    I = XX(t, ..., 参数=默认值)

全用默认时末尾不用再写参数，要改哪个就按名传哪个，也可以在末尾按位置加，
不用再构造 params 元组。

返回长度 n_node 的耦合电流，只作用于一个状态分量，由调用方塞进节点的 I_cpl，
例如：

    I = dp.couples.diffusion_coupling(t, y[:n_node], pre_ids, post_ids, weights, D=0.5)
    dy = dp.nodes.FHN_model(t, y, (I, 0.))

    I = dp.synapse_alpha_coupling(t, pre_times, post_v, pre_ids, post_ids, weights)

导出清单
--------
    diffusion_coupling                来自 diffusion.py      电扩散，边表
    diffusion_2d_no_flow4              来自 diffusion_2d.py   无流边界 4 邻接
    diffusion_2d_no_flow8              来自 diffusion_2d.py   无流边界 8 邻接
    diffusion_2d_periodic4             来自 diffusion_2d.py   周期边界 4 邻接
    diffusion_2d_periodic8             来自 diffusion_2d.py   周期边界 8 邻接
    synapse_alpha_coupling             来自 synapse_alpha.py   alpha 化学突触
    synapse_sigmoidal_coupling         来自 synapse_sigmoidal.py
    synapse_exp_coupling              来自 synapse_exp.py    指数衰减电导突触（含 AMPA）
    synapse_nmda_coupling             来自 synapse_nmda.py   NMDA 突触，逐边电导
    synapse_nmda_instant_coupling      来自 synapse_nmda.py   NMDA 突触，瞬时核
    higher_synergy_coupling            来自 higher_synergy.py      高阶协同乘积
    higher_diffusion_coupling          来自 higher_diffusion.py    高阶扩散
    higher_simplicial_coupling         来自 higher_simplicial.py   高阶协同偏差

整个子包在顶层也可直接用，dp.diffusion 与 dp.couples.diffusion 是同一个对象。

稀疏写法
--------
一是边表：pre_ids、post_ids、weights 三个长度 E 的数组，一次加法走完所有边，
聚合用 np.bincount，复杂度 O(n_node + E)。突触类都是这种。
二是网格差分：二维扩散每个点只碰上下左右或再加四个对角，用数组平移实现，
代价 O(n_node)，不建边表也不建矩阵。

高阶耦合（higher_* 三个）是第三种口径：吃 order_edge_ids 的全排列输出，
pre_ids 是 (n_rows, d) 二维多列，post_ids 一列，逐行算乘积或均值差，
再用 bincount 聚合。三者区别：
    higher_synergy    前节点状态直接相乘，纯协同，不能拆成两两之和
    higher_diffusion  前节点平均减后节点，守恒的高阶扩散
    higher_simplicial 前节点相对后节点的偏差相乘，状态一致时自动消失

INFO 字典的字段固定，耦合没有状态变量和初值：
    'name'     耦合名
    'params'   参数名到默认值的字典，键名和默认值与函数签名完全一致，
               要改参数时直接按名取，不用再转元组
    'sparse'   稀疏存储用到的数组，或差分的邻接方式
    'returns'  返回值的形式
    'init'     状态量的推荐初值，标量，直接拿来用；无状态的耦合是空字典
    'init_note' 初值的形状与理由

一个模块只有一个函数时，INFO 就是这一份字典；一个模块有两个函数时
（synapse_nmda），外层以函数名为键，内层字段与上面完全一致：

    dp.couples.diffusion.INFO['params']['D']                          单函数模块
    dp.couples.synapse_nmda.INFO['synapse_nmda_coupling']['params']['tau_NMDA']

推荐初值一览
------------
    diffusion                     无状态，不需要
    diffusion_2d                  无状态，不需要
    synapse_alpha                 pre_times = -1e9，形状 (n_node,)
    synapse_sigmoidal             无状态，不需要
    synapse_exp                   g = 0.0，形状 (E,)
    synapse_nmda（逐边电导）      g = 0.0，形状 (E,)
    synapse_nmda（瞬时核）        pre_times = -1.0，形状 (n_node,)

用法：

    info = dp.couples.synapse_nmda.INFO['synapse_nmda_coupling']
    g = np.full(E, info['init']['g'])        # 每条边电导 0
    I = dp.synapse_nmda_coupling(t, spike, V, g, dt, pre_ids, post_ids, weights)

    info = dp.couples.synapse_alpha.INFO
    pre_times = np.full(n_node, info['init']['pre_times'])

E 是边数，n_node 是节点数，两者不同，别拿 n_node 去铺 g。

查看方式：
    dp.couples.diffusion.INFO
    dp.couples.synapse_alpha.INFO['params']

所有模块都从 INFO['params'] 取参数，键名与函数签名同名同默认值，直接按名传即可：

    D = dp.couples.diffusion.INFO['params']['D']
    I = dp.diffusion_coupling(t, x, pre_ids, post_ids, weights, D)

    tau_syn = dp.couples.synapse_alpha.INFO['params']['tau_syn']
    I = dp.synapse_alpha_coupling(t, pre_times, post_v, pre_ids, post_ids,
                                  weights, tau_syn=tau_syn)
"""

from .diffusion import diffusion_coupling
from .diffusion import INFO as DIFFUSION_INFO

from .diffusion_2d import diffusion_2d_no_flow4
from .diffusion_2d import diffusion_2d_no_flow8
from .diffusion_2d import diffusion_2d_periodic4
from .diffusion_2d import diffusion_2d_periodic8
from .diffusion_2d import INFO as DIFFUSION_2D_INFO

from .synapse_alpha import synapse_alpha_coupling
from .synapse_alpha import INFO as SYNAPSE_ALPHA_INFO

from .synapse_sigmoidal import synapse_sigmoidal_coupling
from .synapse_sigmoidal import INFO as SYNAPSE_SIGMOIDAL_INFO

from .synapse_exp import synapse_exp_coupling
from .synapse_exp import INFO as SYNAPSE_EXP_INFO

from .synapse_nmda import synapse_nmda_coupling
from .synapse_nmda import synapse_nmda_instant_coupling
from .synapse_nmda import INFO as SYNAPSE_NMDA_INFO

from .higher_synergy import higher_synergy_coupling
from .higher_synergy import INFO as HIGHER_SYNERGY_INFO

from .higher_diffusion import higher_diffusion_coupling
from .higher_diffusion import INFO as HIGHER_DIFFUSION_INFO

from .higher_simplicial import higher_simplicial_coupling
from .higher_simplicial import INFO as HIGHER_SIMPLICIAL_INFO
