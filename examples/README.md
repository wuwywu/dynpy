# examples

示例分成五个文件夹，节点、耦合、连接、工具、同步各占一个，互不混放。

    nodes/      15 个节点测试，一个文件一个节点
    couples/    7 个耦合，一个文件一种耦合
    connect/    拓扑生成、网络数据读取、高阶结构转换
    utils/      峰值工具、延迟器、Lyapunov 指数这类与具体模型无关的通用件
    sync/       带传导延迟的无标度 HH 网络同步研究

每个文件独立运行，初值取自该对象自己的 INFO，模型参数走签名默认值。跑完打印关键数字，
直接弹出图，看过就关，不往磁盘写图片。

运行方式：

    cd nodes    && python3 test_FHN.py
    cd couples  && python3 test_diffusion.py
    cd connect  && python3 test_small_world.py
    cd utils    && python3 test_spikes.py
    cd utils    && python3 test_lyapunov.py
    cd utils    && python3 test_noise.py
    cd utils    && python3 test_crossings.py
    cd utils    && python3 test_plot_fonts.py
    cd sync/2023-NonlinearDyn-temperature-sync && python3 test_sync_delay.py

## 参数约定

节点和耦合的模型参数都直接写在函数签名上，每个参数带默认值，参数名和该对象 INFO 里
params 字典的键完全一致。

- 全用默认时调用处不用再写参数，例如 `RK4(FHN_model, t, y, dt)`。
- 节点示例统一用自有的 numba `RK4` 定步长，自己写循环存轨迹，不依赖 scipy。
  只有 ZBKE 是强刚性模型，显式 RK4 需要极小步长不现实，保留 `solve` 加隐式 LSODA。
- 要改哪个参数就按名传，例如 `FHN_model(t, y, a=0.1)`，也可以在末尾按位置透传。
- 不再构造 `params=(...)` 元组，也不用把 INFO 的 params 转成元组。INFO 只用来查看参数、
  取初值和推荐状态量。
- 积分器 `Euler、Heun、RK4、discrete` 用 `*args` 透传，不传时模型走全部默认参数。

## nodes/

一个文件一个节点，几个节点同步跑同样的时长，画它们的第一个状态变量。
连续模型都用自有的 numba RK4 定步长，自己写循环，模型参数走默认值，只给零耦合电流。

    test_FHN.py             FHN_model，RK4 定步长
    test_FHN_mag.py         FHN_mag_model，RK4 定步长
    test_HH.py              HH_model，RK4 定步长
    test_HR.py              HR_model，RK4 定步长
    test_Iz.py              Iz_model，RK4 步进并每步调用 spikes_eval_Iz 复位
    test_Lorenz.py          Lorenz_model，RK4 定步长
    test_Rossler.py         Rossler_model，RK4 定步长
    test_Rulkov.py          Rulkov_model，离散映射走 300 步
    test_ML.py              ML_model，RK4 定步长
    test_Huber_Braun.py     Huber_Braun_model，RK4 定步长
    test_HP.py              HP_model，RK4 定步长
    test_ZBKE.py            ZBKE_model，强刚性，solve 加隐式 LSODA
    test_Duffing.py         forced_Duffing_model，受迫杜芬振子，RK4 定步长
    test_vanderPol.py       forced_vanderPol_model，受迫范德波尔振子，RK4 定步长
    test_Chialvo.py         Chialvo_model，离散映射走 300 步

## couples/

一个文件一种耦合，都接到 FHN 或一条边上，让返回值有明确的物理含义。

    test_diffusion.py           12 个 FHN 节点环形电扩散，看同步过程
    test_diffusion_2d.py        30x30 个 FHN 节点铺成网格，中心激发后向外扩散
    test_synapse_alpha.py       三个前节点 t = 0 放电，看 alpha 核与电流
    test_synapse_sigmoidal.py   前节点膜电位从 -80 扫到 20，看门控与电流
    test_synapse_exp.py         一次放电后电导的指数衰减
    test_synapse_nmda.py        镁阻滞的电压依赖，逐边电导与瞬时核两种写法对比
    test_higher_coupling.py     二阶超边上协同乘积、高阶扩散、协同偏差三种耦合对比与动力学

耦合示例里的几个约定：

- 高阶耦合吃 `order_edge_ids` 的多列 `pre_ids`（几阶就几列）、`post_ids` 和 `weights`，
  一条超边全排列后对每个节点重复 d! 份，要单份就把 D 除以 d!。

- 扩散只作用在膜电位上，所以传 `y[:n_node]` 而不是整个 `y`，返回的电流塞进 `I_cpl` 的第一个分量。
- 突触类的边表是三组长度 E 的数组，同一个后节点的多条入边由 `bincount` 自动累加。
- `pre_times` 未放电的节点保持 INFO 里给的初值，alpha 是 `-1e9`，NMDA 瞬时核是 `-1.0`，填 0 会被当成在 t = 0 放过电。
- 逐边电导的 `g` 是状态量，长度是边数 E 不是节点数 n_node，NMDA 的 `g` 在函数里原地更新。
- 耦合依赖当前状态时不能用 `dp.solve`，要自己写步进循环，每步先算电流再走一步节点。

## connect/

一个文件一类结构，打印边数与结构核对，稠密的那几幅图直接看形状。

    test_random_graph.py   概率版与固定边数版，以及有向版的度分布
    test_scale_free.py     无标度图，直方图与双对数看重尾
    test_small_world.py    重连概率从 0 到 1，聚类系数与平均路径的变化
    test_lattice.py        环、网格、二分随机，网格画成节点图
    test_multiplex.py      多路复用，同一组节点叠多层，取层、合并与三维张量
    test_rewire.py         重连比例对度分布的影响，边数始终守恒
    test_convert.py        边表与矩阵互转，带权边叠加与 tol 过滤，转换在 tools
    test_datasets.py       真实网络，以及从本地文件读边表
    test_higher_order.py   超图、单纯复形、XGI 互转，高阶边逐阶枚举、展开与高阶拉普拉斯
    test_all_connect.py    全功能测试，按 builders、tools、datasets 顺序直接调用每个公开函数

本层的几个约定：

- 每个造图函数三个入口：普通入口带 dense 切换，`dense=False`（默认）返回边表
  `(pre_ids, post_ids, weights)`，`dense=True` 返回矩阵。
  另外两个固定类型的 `@njit` 函数，`<name>_edges` 出边表、`<name>_matrix` 出矩阵，
  要在别的 njit 并行循环里造图，直接调用这两个函数。
- 顶层 dp 放每个造图函数的普通入口，有向版、njit 函数和 INFO 在 `dp.connect`，
  完整实现在 `dp.connect.builders`。功能不丢，只是要变体时多写一层路径。
- 高阶相互作用只围绕边数组和 xgi 对象，不另搞关联矩阵，建立与转换就三件事：
  逐阶建边用 `higher_edges`、`next_order_edges`，边数组转 xgi 用 `to_xgi`，
  按阶取节点前ID和节点后ID用 `order_edge_ids`。
- 完整工作流：邻接矩阵或任一阶边先用 `higher_edges` 逐阶找边，再用 `to_xgi`
  建 xgi 复形或超图，最后用 `order_edge_ids` 指定阶取 ID。
- `to_xgi` 可选 `weights` 带边权重：单阶边喂一个数组（或标量），全阶字典喂
  `{order: 权重数组}`，权重存在 xgi 的 weight 属性上，不给就是无权。
  复形自动补出来的低阶边没有显式权重，只有你给的边带权重。
- 边表与矩阵互转是对已有网络的动作，放 `tools/convert.py`，不在 builders。
- 无向图每条边存两次，`pre_ids` 与 `post_ids` 反过来也都在，所以度直接 `bincount(pre_ids)` 就行。
- `grid_2d` 的节点按行优先编号 `idx = i * ny + j`，画图时 `divmod(idx, ny)` 就能拆回行列。
- 多路复用在 `multiplex.py`，同一组节点叠多层，只负责建立：
  稀疏用带层编号的四数组，稠密用三维张量，不做取层和合并。
- `rewire` 会自己判断输入对不对称，对称就只在上三角重连再成对展开，重连前后边数不变。
- 造结构的 `_edges`、`_matrix` 都是 `@njit`，在别的 `@njit` 函数里可以直接调，
  返回的边表元组或矩阵直接接，适合在并行循环里按不同参数造多个网络。
- 所有真实数据就放 `real_datasets/` 一个目录，不再套子目录，两个 .mtx 直接放这里，
  以后下载的 networkx 图文件和 xgi json 也放这里。
  清单里按 `kind` 认清来源：`networkx`、`matrix_market`、`file`、`xgi`。
- 三个文件对应三种来源，一看就知道用什么读真实网络：
  `networkx_real_networks.py`（用 networkx 读自带的四个）、
  `xgi_real_networks.py`（用 xgi 读高阶 json）、
  `real_networks.py`（直接读自己下载的 mtx，走 scipy）。
  对外只给四个入口，底层读取函数不对外：
  `available_datasets()` 看清单、`load_dataset(name)` 取普通网络、
  `load_xgi_dataset(name)` 取高阶、`load_from_path(path)` 给路径读。
  用什么库读就返回什么原生对象：networkx 的返回 nx 图，xgi 的返回 xgi.Hypergraph，
  mtx 默认返回 scipy 稀疏矩阵，传 `dense=True` 返回稠密 ndarray。
  要接耦合再用 `from_networkx` 转边表，xgi 用 `order_edge_ids` 按阶取 ID。
- 不写下载接口，数据自己在浏览器里下，下完放进对应目录，这里只读本地。下载地址：
  Network Repository 为 `https://networkrepository.com/`，在数据集页面选 Matrix Market
  格式，下 zip 解压拿 .mtx。两个自带数据的具体页面：
  `celegansneural` 为 `https://networkrepository.com/celegansneural.php`，
  `power-US-Grid` 为 `https://networkrepository.com/power-US-Grid.php`；
  XGI 数据仓库为 `https://github.com/xgi-org/xgi-data`，下对应 json。
- networkx 的四个数据集随包自带，不需要下载。
- mtx 直接返回 scipy 稀疏矩阵，文件头写 symmetric 的只存上三角，scipy 读出来保持原样，
  写 general 的是有向。要框架边表就用 `from_networkx`，无向时它会补成两个方向。
- 自己下载的 mtx 不用转格式，给路径就行；gml 或 graphml 走 networkx，json 走 xgi。
- 高阶在 datasets 里直接拿 xgi 对象；要按阶取节点前ID、节点后ID，用 `order_edge_ids`，
  喂 xgi 对象或边数组都行，节点前 ID 的列数等于阶数。
- 查看网络性质用 `tools/measure.py`：`network_properties(G)` 用 networkx 看普通网络，
  `hypergraph_properties(H)` 用 xgi 看高阶网络，都算规模、度、密度、连通、
  聚类、相关系数等，返回标量字典。不连通时直径和平均路径给 None，小图算不出的相关系数给 None。
- 画网络图用 `tools/drawing.py`：`draw_network(G)` 用 networkx 画普通网络，
  节点按度着色、有向自动带箭头；`draw_hypergraph(H)` 用 xgi 画超图，超边画成半透明区域；
  `draw_hypergraph_bipartite(H)` 用二部图画，节点和超边各一侧。要并排画就自己建 fig 传 ax。
  图里有中文先调 dp.plotting.setup_plot_fonts()。
- 高阶按阶取 ID 用 `order_edge_ids(data, order)`，吃边数组（单阶或全阶字典）或 xgi 对象：
  一条 order 阶边枚举全部 (order+1)! 个有向排列，节点前 ID 形状 (n_edges * (order+1)!, order)，
  几阶就几列，节点后 ID 形状 (n_edges * (order+1)!,)。一阶 2 个方向、二阶 6 个、三阶 24 个，
  不做团展开，保留高阶结构，稀疏排列正好对应高阶邻接张量里的置 1 位置。
  要在 njit 并行循环里用，调固定吃数组的 `order_edge_ids_from_edges(edges, order)`，
  建张量用 `edges_tensor_flat(n_node, edges)` 出一维数组，多维 reshape 在 Python 层做。
- connect 按动作阶段分三块：`builders` 造网络，全 numba 零外部库，普通和高阶造图都在这；
  `datasets` 读真实网络，用什么库读就返回什么原生对象；`tools` 是拿到网络后的分析工具，
  转换、性质、拉普拉斯、画图集中在这，自写 numba 方法和外部库方法都有。
- 高阶边按阶数讲，k 阶边含 k+1 个节点，一阶边是普通边，二阶边含三个节点，依次往上。
  入口喂邻接矩阵或边数组都行，内部自动识别：方阵且存边权的是邻接矩阵，
  列数为阶数加一的是边数组。给邻接矩阵就直接用它验证，给边数组就从边里反推连接关系。
  通用入口是 `higher_edges(data, order=None, max_order=None)`，阶数自己控制：
  给 `order=k` 只取那一阶的边数组，网络没有这一阶给 None；不给 order 返回全部阶的字典，
  用 `max_order` 控制到哪阶停。
  单步核心 `next_order_edges(data)` 让两条共享前 k-1 个节点、只在最后节点不同的
  k 阶边合并，验证两个新节点之间有边后得到 k+1 阶边，它不挑阶，喂几阶就出下一阶。
  `edges_tensor(n_node, edges)` 用边数组建高阶邻接张量，阶数由边的列数决定，
  一条二阶边占 6 个排列，建好后给 `laplacian_from_tensor`。
- 拉普拉斯全部集中在 `tools/laplacian.py`，自写的和外部库的都有，按手头数据选，
  顶层 dp 也能直接调。
  普通网络：自写 numba 的 `laplacian(pre_ids, post_ids, weights, n_node)` 吃边表；
  外部库的 `networkx_laplacian(G, normalized=False)` 吃 nx 图，调 nx 返回稀疏矩阵。
  高阶网络：自写 numba 的 `laplacian_from_tensor` 从张量、`laplacian_from_hyperedges`
  从超边数组算。xgi 拉普拉斯有三个入口，区别在除什么：
  `xgi_laplacian(H, order, rescale_per_node, sparse)` 是单阶 L_d = d*K - A，
  rescale_per_node=True 时除以阶数 d；
  `xgi_multiorder_laplacian(H, orders, weights, ...)` 各阶加权后按该阶平均度归一叠加；
  `xgi_normalized_laplacian(H, weighted, sparse)` 除节点度平方根和超边规模，有孤立节点会报错。
  自写与外部库结果已对拍一致，注意权重口径：nx、xgi 默认读边的权重，
  自写吃的边表权重取决于 from_networkx 有没有传 weight_attr，口径对齐才一致。
  Hodge 拉普拉斯要喂 xgi.SimplicialComplex，直接在 xgi 对象上用，不另包接口。

## utils/

峰值工具与延迟器，与具体节点、具体耦合都无关。

    test_spikes.py    6 个 FHN 跑的波上做峰值检测、记录峰值时间，再算 ISI、CV、KOP 与局部峰谷，
                      同步因子同时演示离线吃波形和运行中在线累加两种用法
    test_lyapunov.py  Lorenz、logistic、单延迟和多延迟系统的 Lyapunov 指数，含解析雅可比、
                      中心差分数值雅可比，以及主稳定性函数扫描
    test_noise.py     高斯白噪声与 OU 色噪声，核对稳态方差、滞后相关与相关时间
    test_crossings.py 带噪声信号的过零点与阈值穿越点，线性插值定位
    test_plot_fonts.py 字体设置，中文、英文、公式各用各的字体，公式可换 STIX 或 CM

本层的几个约定：

- 峰值分两步，先检测再统计，检测每步调用一次，时间参数 t 在第一位，与节点和耦合一致：
  `spikes_eval(t, mem_potential, th_high, th_low, flag, flaglaunch, firingTime)` 判断这一步
  哪些节点刚跨过高阈值，降到低阈值以下才允许下一次；
  `record_spike_times(t, flaglaunch, spike_times, spike_counts, max_spikes)` 把发放时刻
  写进峰值时间表。`flag`、`flaglaunch` 要一直留着并每次传同一份，状态才连贯。
- 峰值时间表形状 `(n_node, max_spikes)`，初始用 np.nan 填满，`spike_counts` 记每个节点已记几次。
  `max_spikes` 给少了尾部峰会被截断。
- 统计三个：`calculate_isi` 返回相邻峰间隔，左对齐、不够填 np.nan；
  `calculate_cv` 返回间隔的标准差除以平均值，越小越规则；
  `calculate_kuramoto(spike_times, dt_phase, min_spike_count)` 由峰值时间插出相位，给平均序参量、
  逐点序参量、相位、峰值编号和有效区间，没有共同完整周期会报错。
  `dt_phase` 是相位重采样步长，不是积分步长；`min_spike_count` 是最少发放次数门槛。
- `find_extrema(series)` 是纯波形处理，按左右邻居找局部峰和谷，不看阈值，返回
  `(peak_values, peak_indices, trough_values, trough_indices)`，峰谷值不足填 np.nan，
  下标不足填 -1 且保持整型，可以直接拿去索引。
  和 `spikes_eval` 的滞回判定不是一回事：阈值法找发放事件，这里找波形转折点。
  `spikes_eval` 只判断和记录，不复位膜电位；需要发放后复位状态的模型用节点层自己的事件函数，
  例如 `dp.nodes.Iz.spikes_eval_Iz`。
- 同步因子有两种用法，数学定义完全相同：离线 `sync_factor(series)` 一次吃完整波形；
  在线先 `sync_factor_buffers(n_node)` 建累加器，循环里每步 `sync_factor_update(x, up, down)`，
  结束 `sync_factor_value(up, down, count)` 取值，不用存完整波形。
- 全部是 numba 函数，可以整段编译进仿真循环。

## sync/

## sync/

带传导延迟的无标度 HH 网络，研究延迟对群体同步的影响。节点用 Euler 定步长，
突触前膜电位经延迟器后再走 sigmoidal 化学突触，同步因子在线累加，KOP 由峰值时间算。
每个复现主题按参考文献建一个子文件夹，命名为年份、期刊简写、简短英文主题，
不写完整标题，示例放在对应文献文件夹里：

    2023-NonlinearDyn-temperature-sync/
        test_sync_delay.py        单次仿真，1000 节点固定延迟，给 KOP、同步因子和发放光栅
        test_sync_delay_scan.py   固定拓扑扫描延迟 tau，画两个量随延迟的变化

扫描用 numba prange 多线程并行：单次网络整体编译，外层 prange 把每个延迟分到独立线程，
各线程缓冲独立、不共享可写状态。稳态下 8 线程相比串行快约 3 倍，没到线性 8 倍是
因为向量化计算受内存带宽限制。

扫描结果能看到多次同步转变：延迟每跨过约一个振荡周期，群体在锁相和失同步之间翻转，
锁相窗口周期性出现。两个量趋势一致，KOP 只看相位更平滑，同步因子对波形差异更敏感。

## 多节点初值

按变量分段构造：

    y0 = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()

不要用 np.tile。状态布局是先 n_node 个节点的第一个变量、再 n_node 个节点的第二个变量，
np.tile 会把同一节点的几个变量排在一起，变量之间错位到别的节点，
表现为 Huber_Braun、HH 这类初值各分量不同的模型直接算出 nan。

## 中文显示

图里的中文用 `dp.plotting.setup_plot_fonts()` 自动挑字体，每个文件开头调用一次。
英文和数字走 Times New Roman，中文逐字符回退，macOS 命中 PingFang SC，Windows 命中
Microsoft YaHei 或 SimHei，两个平台都不用另外设字体。公式用 STIX 字体，中文、
英文和 `$` 公式写在同一文本也能各用各的字体，正常显示，不需要切换模式。
