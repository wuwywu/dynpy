# dynPy

基于 Numba 加速的非线性动力学与复杂网络脚本集，全程函数式封装，不使用类层级。
节点、耦合、网络、积分和分析工具各自独立，签名统一，可整段编译进仿真流程。

## 定位说明

这个项目是**个人脚本集，没有正式发布，也没有上传到 PyPI**，因此不能通过 `pip install dynpy` 安装。

它的使用方式是直接引用源码文件夹：把 `dynpy` 目录放进自己的项目，或在运行时把它的位置告诉 Python，然后像普通包一样 `import dynpy`。第三方依赖照常通过 pip 安装，唯独 dynpy 本身不走安装流程。

## 特性

- 全函数式，每个模型、每种耦合、每类网络独立成文件，不做通用 model/kind 分派。
- 核心计算全部用 `@njit(cache=True)` 包裹，函数之间可在 Numba 内部直接调用，编译结果写盘缓存，二次启动直接读取。
- 右端统一签名 `(t, y, ...)`，模型参数写在签名上并带默认值；每个对象配一个 `INFO` 字典，登记参数、初值、状态量和推荐算法。
- 覆盖连续、离散、延迟三类系统，支持高阶网络、Lyapunov 指数、同步分析、噪声生成和多种化学突触。

## 目录结构

```
dynpy/
├── __init__.py          包入口，先导入子包，再把常用名字提到顶层
├── algorithms.py        定步长积分 Euler、Heun、RK4、discrete，以及 scipy solve 封装
├── nodes/               节点模型，一个文件一个模型
├── couples/             耦合与突触，全部稀疏写法
├── connect/
│   ├── builders/        造网络，纯 Numba，普通网络与高阶网络
│   ├── tools/           表示转换、性质度量、拉普拉斯、网络绘图
│   └── datasets/        真实网络数据与读取，含自带 mtx
├── utils/               延迟器、峰值与同步统计、Lyapunov、噪声、种子、绘图字体
└── examples/            每个函数一个可运行示例，详见 examples/README.md
```

## 运行环境与依赖

Python 3.10 及以上，开发环境为 Python 3.14。完整导入需要以下第三方库：

| 库 | 作用 | 开发版本 |
|---|---|---|
| numpy | 数组基础 | 2.5.3 |
| numba | JIT 编译 | 0.67.0 |
| scipy | 自适应积分、mtx 读取 | 1.18.1 |
| matplotlib | 绘图 | 3.11.2 |
| networkx | 网络数据与性质 | 3.7 |
| xgi | 高阶网络数据与性质 | 0.10.2 |

只安装这些依赖，不安装 dynpy 本身：

```
pip install numpy numba scipy matplotlib networkx xgi
```

其中 numpy 和 numba 是核心，定步长仿真只依赖这两个；scipy、matplotlib、networkx、xgi 服务于自适应积分、绘图、真实数据和外部库互转。由于顶层导入链会引用到这些模块，建议全部安装。

## 如何引用源码

dynpy 是一个带 `__init__.py` 的普通包目录，只要让 Python 能在搜索路径里找到它的父目录即可。下面四种方式任选。

**方式一：直接复制进项目**

把整个 `dynpy` 文件夹放到项目根目录，与你的脚本同级，然后直接导入：

```python
import dynpy as dp
```

**方式二：脚本内用 sys.path 指向父目录，不复制**

如果 `dynpy` 放在别的位置，在脚本顶部把它的父目录加进搜索路径。假设目录结构是 `工作区/dynpy`，脚本在 `工作区/code/run.py`：

```python
import os
import sys

sys.path.insert(0, os.path.abspath('..'))   # 指向 dynpy 的父目录
import dynpy as dp
```

框架自带的 examples 就是这种写法，通过 `__file__` 定位，避免受当前工作目录影响。

**方式三：用 PYTHONPATH 环境变量**

命令行运行前，把父目录写进 `PYTHONPATH`，脚本里不用做任何路径处理：

```bash
PYTHONPATH=/路径/到/父目录 python3 run.py
```

**方式四：Jupyter Notebook 或 IDE**

在 notebook 第一个单元里用方式二的 `sys.path.insert`，或在 IDE 的解释器路径设置里把父目录加进去，之后所有单元都能直接 `import dynpy`。

## 快速上手

**例 1：多节点 FHN 定步长仿真**

```python
import numpy as np
import dynpy as dp

n_node = 5
info = dp.nodes.FHN.INFO['FHN_model']
y = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()

dt, steps = 0.05, 1000
for k in range(steps):
    y = dp.RK4(dp.FHN_model, k * dt, y, dt)
```

**例 2：造网络并接扩散耦合，完整闭环**

```python
import numpy as np
import dynpy as dp

n_node = 20
# ER 随机图，默认返回边表 (pre_ids, post_ids, weights)
pre_ids, post_ids, weights = dp.random_graph(n_node, probability=0.2)

info = dp.nodes.FHN.INFO['FHN_model']
y = np.outer(np.array(info['y0']), np.ones(n_node)).ravel()

dt, steps = 0.05, 2000
for k in range(steps):
    I = dp.diffusion_coupling(k * dt, y[:n_node],
                              pre_ids, post_ids, weights, D=0.5)
    y = dp.RK4(dp.FHN_model, k * dt, y, dt, (I, 0.))
```

**例 3：用数值雅可比算 HR 的最大 Lyapunov 指数**

```python
mle = dp.max_lyapunov_exponent_numerical(
    dp.HR_model, np.array([0.1, 0.1, 0.1]), 0.01, 2000, 3000)
```

## 模块详解

### nodes，节点模型

共 14 个模型文件、15 个右端函数。每个文件顶层有一个 `INFO` 字典，键是函数名，值含 `name`、`n_state`、`state`、`params`、`y0`、`method`。

连续时间模型：

- `FHN.py`：FHN_model 和带磁通的 FHN_mag_model
- `HH.py`：Hodgkin-Huxley
- `HR.py`：Hindmarsh-Rose 簇放电
- `Huber_Braun.py`：Huber-Braun 温度神经元
- `Lorenz.py`、`Rossler.py`：经典混沌系统
- `ML.py`：Morris-Lecar
- `HP.py`：Hastings-Powell 生态模型
- `ZBKE.py`：非无量纲化 ZBKE，强刚性，建议走隐式 LSODA
- `Duffing.py`：forced_Duffing_model，受迫杜芬
- `vanderPol.py`：forced_vanderPol_model，受迫范德波尔

离散映射模型：

- `Rulkov.py`：Rulkov_model
- `Chialvo.py`：Chialvo_model
- `Iz.py`：Izhikevich 模型，另带事件函数 spikes_eval_Iz 做放电后复位

### couples，耦合与突触

返回长度 `n_node` 的耦合电流，由调用方塞进节点的 `I_cpl`。

- 扩散类：diffusion_coupling，以及二维网格的 diffusion_2d 四个函数，区分无流和周期边界、4 邻接和 8 邻接
- 突触类：synapse_alpha、synapse_sigmoidal、synapse_exp、synapse_nmda（含逐边电导和瞬时核两种）
- 高阶类：higher_synergy（协同乘积）、higher_diffusion（高阶扩散）、higher_simplicial（协同偏差）

### connect，网络建立与分析

按动作阶段分三块：

- `builders/`：ER 随机图、BA 无标度、WS 小世界、环与网格、binary 随机、重连、多路复用、高阶边。每个造图函数默认返回边表，传 `dense=True` 返回矩阵；另配 `_edges` 和 `_matrix` 两个固定类型的 njit 函数，供在并行循环里调用。
- `tools/`：边表与矩阵互转、networkx 互转、xgi 转换、网络性质度量、普通与高阶拉普拉斯、网络绘图、按阶取高阶节点 ID。
- `datasets/`：读取 networkx 自带数据、XGI 高阶数据和本地 mtx，自带两个真实网络 celegansneural 和 power-US-Grid，用什么库读就返回什么原生对象。

### utils，通用工具

- 延迟器：delayer 和 make_delay_buf，支持固定延迟和逐变量不同延迟
- 放电统计：spikes_eval、record_spike_times、calculate_isi、calculate_cv、find_extrema
- 同步分析：sync_factor 离线版和在线累加版、calculate_kuramoto
- Lyapunov：连续、离散、延迟各有解析入口和 numerical 入口，另含 numerical_jacobian 和基准系统库 lyapunov_systems
- 噪声：gaussian_white_noise、gaussian_color_noise（OU 过程）
- 种子：set_seed、set_seed_numba
- 绘图：子模块 plotting，含字体设置

### algorithms，积分器

定步长的 Euler、Heun、RK4、discrete 全部 njit 化，统一用 `*args` 透传模型参数；`solve` 是 scipy solve_ivp 的封装，用于自适应步长和刚性系统。

## 设计约定

- **函数签名**：节点内核统一为 `(t, y, I_cpl, 具名模型参数...)`，参数带默认值，全用默认时调用处不用写参数，要改就按名传或在末尾按位置加，不构造 params 元组。
- **状态布局**：多节点状态按变量分段，长度为 `n_state × n_node`，先放所有节点的变量 1，再放变量 2。
- **多节点初值**：用 `np.outer(np.array(y0), np.ones(n_node)).ravel()`，不要用 `np.tile`，后者会把同一节点的变量错位到别的节点。
- **随机种子**：`dp.set_seed(seed)` 一次设置标准库 random、NumPy、Numba 三个随机源；njit 内部用 `set_seed_numba(seed)`。
- **绘图字体**：画图前调用 `dp.plotting.setup_plot_fonts()`，中文、英文数字和公式各用各的字体，跨平台自动挑选。
- **缓存与垃圾**：`__pycache__`、`*.pyc`、`*.nbi`、`*.nbc`、`.DS_Store`、`._*` 都已在 `.gitignore` 中忽略，本地保留缓存以加速，归档时不会带入。

## 运行示例

examples 目录按 nodes、couples、connect、utils、sync 分类，每个脚本独立运行，初值取自对应对象的 INFO，参数走签名默认值，运行后打印关键数字并弹出图。完整清单和各层约定见 `examples/README.md`。
