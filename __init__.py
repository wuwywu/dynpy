# encoding: utf-8
"""dynPy 包入口，逐层填充。

两种用法
--------
直接调用，名字都提到包顶层：

    import dynpy as dp

    dp.FHN_model(t, y)
    dp.RK4(dp.FHN_model, t, y, dt)
    dp.solve(dp.FHN_model, (0., 50.), y0)
    # 要改参数时按名传，或在末尾按位置加
    dp.FHN_model(t, y, a=0.1)

按分类调用，结构更清楚：

    dp.nodes.FHN_model
    dp.nodes.HH_model
    dp.algorithms.RK4
    dp.algorithms.solve

两种写法指向同一批对象，只是路径长短不同。

当前结构
--------
    dynpy/
        __init__.py     本文件，先导入子包，再把常用名字提到顶层
        algorithms.py   定步长方法 Euler、Heun、RK4、discrete，以及 solve 封装
        nodes/          每个模型一个文件，文件名与模型名对应
        couples/        每种耦合一个文件，全部用稀疏写法
        connect/        按动作阶段分，builders 造网络（numba）、datasets 读真实数据、
                        tools 分析网络（转换、性质、拉普拉斯、画图）
        utils/          通用工具，与节点和耦合无关：延迟器、峰值检测与 ISI/CV/KOP 统计

算法只有一个文件，就直接放在包根当模块用；节点、耦合、连接各自成目录。
判断标准是内容够不够撑起一个目录，不是形式统一。

网络数据本身就是连接结构，取来就是边表或关联矩阵，所以并进 connect，
不单独开一层。

接口分层规则（记住这一条就够了）
--------------------------------
顶层 dp.xxx 只放每个功能最常用的主入口，造图默认给边表。
同一功能的其他形态按路径往下找：

    要矩阵就传 dense=True，要有向图、要看 INFO 元数据，去 dp.connect
    造图的完整实现和全部变体在 dp.connect.builders
    边表与矩阵互转、真实数据与外部库在 dp.connect.tools 和 dp.connect.datasets

这样顶层保持精简，进阶功能一个不丢，只是多写一层路径。

后续新增连接、分析等模块时，在这里补一行子包导入，
再把要暴露的名字提到顶层即可。
"""

from . import algorithms
from . import nodes
from . import couples
from . import connect
from . import utils

# 算法直接放到顶层
from .algorithms import Euler, Heun, RK4, discrete, solve

# 节点直接放到顶层
from .nodes import (
    FHN_model,
    FHN_mag_model,
    HH_model,
    HR_model,
    Iz_model,
    spikes_eval_Iz,
    Lorenz_model,
    Rossler_model,
    Rulkov_model,
    ML_model,
    Huber_Braun_model,
    HP_model,
    ZBKE_model,
    forced_Duffing_model,
    forced_vanderPol_model,
    Chialvo_model,
)

# 延迟器和放电工具
from .utils import delayer
from .utils import make_delay_buf
from .utils import firing_buffers
from .utils import spikes_eval
from .utils import record_spike_times
from .utils import calculate_isi
from .utils import calculate_cv
from .utils import find_extrema
from .utils import sync_factor
from .utils import sync_factor_buffers
from .utils import sync_factor_update
from .utils import sync_factor_value
from .utils import calculate_kuramoto
from .utils import numerical_jacobian
from .utils import max_lyapunov_exponent
from .utils import lyapunov_spectrum
from .utils import max_lyapunov_exponent_numerical
from .utils import max_lyapunov_exponent_discrete
from .utils import lyapunov_spectrum_discrete
from .utils import max_lyapunov_exponent_discrete_numerical
from .utils import max_lyapunov_exponent_delay
from .utils import max_lyapunov_exponent_delay_discrete
from .utils import max_lyapunov_exponent_delay_numerical

# 测试系统只走子模块，用 dp.lyapunov_systems.lorenz 访问，不提到顶层
from .utils import lyapunov_systems

# 噪声与时间序列工具
from .utils import gaussian_white_noise
from .utils import color_noise_buffers
from .utils import gaussian_color_noise
from .utils import find_crossings
from .utils import set_seed, set_seed_numba

# 绘图辅助走子模块，用 dp.plotting.setup_plot_fonts 切换字体
from .utils import plotting

from .couples import (
    diffusion_coupling,
    diffusion_2d_no_flow4,
    diffusion_2d_no_flow8,
    diffusion_2d_periodic4,
    diffusion_2d_periodic8,
    synapse_alpha_coupling,
    synapse_sigmoidal_coupling,
    synapse_exp_coupling,
    synapse_nmda_coupling,
    synapse_nmda_instant_coupling,
    higher_synergy_coupling,
    higher_diffusion_coupling,
    higher_simplicial_coupling,
)

# 拓扑放到顶层，每个结构默认给 (pre_ids, post_ids, weights) 边表。
# 要矩阵传 dense=True，有向版本和 INFO 都在 dp.connect 里，需要时按路径取。
from .connect import (
    random_graph,
    scale_free,
    small_world,
    ring_lattice,
    grid_2d,
    binary_random,
    rewire,
    to_dense,
    to_edge_list,
    summary,
)

# 取数据放到顶层，三个入口够用，其余在 dp.connect.datasets 里
from .connect import (
    available_datasets,
    load_dataset,
    load_from_path,
    load_xgi_dataset,
)

# nx 图与框架边表互转，读到 nx 数据要接耦合就用它
from .connect import from_networkx, to_networkx

# 用 networkx 和 xgi 查看网络性质
from .connect import network_properties, hypergraph_properties

# 用 networkx 和 xgi 画网络图
from .connect import (draw_network, draw_hypergraph,
                      draw_hypergraph_bipartite)

# 拉普拉斯：自写 numba 和外部库都在这，普通网络、高阶网络按需选
from .connect import (
    laplacian, networkx_laplacian,
    xgi_laplacian, xgi_multiorder_laplacian, xgi_normalized_laplacian,
)

# 高阶相互作用，只保留三件事：逐阶建边、转 xgi、按阶出节点前ID和节点后ID
from .connect import (
    # 逐阶建立高阶边
    next_order_edges,
    higher_edges,
    # 边数组转 xgi，复形或超图
    to_xgi,
    # 指定阶取节点前ID、节点后ID，吃边数组或 xgi
    order_edge_ids,
    # 高阶邻接张量，边数组按全排列建张量
    edges_tensor,
    laplacian_from_tensor,
    laplacian_from_hyperedges,
)

# 多路复用：同一组节点叠多层，只负责建立
from .connect import (
    multiplex_network,
)
