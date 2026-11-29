# encoding: utf-8
"""节点子包。

每个文件一个模型，文件名与模型名对应。这里只做导出，不放实现。
所有内核的签名统一为 (t, y, I_cpl, 具名参数...)，模型参数都写在签名上并带默认值，
与 solve_ivp 的 fun(t, y, *args) 一致，不用构造 params 元组。

导出清单
--------
    FHN_model, FHN_mag_model          来自 FHN.py
    HH_model                          来自 HH.py
    HR_model                          来自 HR.py
    Iz_model, spikes_eval_Iz          来自 Iz.py
    Lorenz_model                      来自 Lorenz.py
    Rossler_model                     来自 Rossler.py
    Rulkov_model                      来自 Rulkov.py
    ML_model                          来自 ML.py
    Huber_Braun_model                 来自 Huber_Braun.py
    HP_model                          来自 HP.py，Hastings-Powell 生态模型
    ZBKE_model                        来自 ZBKE.py，非无量纲化 ZBKE 模型
    forced_Duffing_model              来自 Duffing.py，受迫杜芬振子
    forced_vanderPol_model            来自 vanderPol.py，受迫范德波尔振子
    Chialvo_model                     来自 Chialvo.py，二维映射神经元

其中 spikes_eval_Iz 是放电事件处理函数，不是 ODE 右端函数。

每个模型文件顶层还有一个 INFO 字典，键是函数名，值为该模型的描述：
    'name'     模型简称
    'n_state'  状态变量个数
    'state'    状态变量名，顺序与 y 的分段一致
    'params'   参数名到默认值的字典
    'y0'       推荐单节点初值
    'method'   建议的积分方式，RK45、LSODA、discrete，事件函数为 event

事件函数 spikes_eval_Iz 也登记在 Iz.py 的 INFO 里，method 为 event，y0 为 None，
它的 params 是 {'thresh', 'c', 'd'} 三项，与内核 params 里的同名项取值相同。
它还多两个键 flaglaunch 和 firingTime，记的是这两个输出数组的分配方式 np.zeros(n_node)，
不是初值的数值，因为 n_node 由调用方的节点数决定，字典里没法给出具体数组。

查看方式：
    dp.nodes.FHN.INFO['FHN_model']
    dp.nodes.HH.INFO['HH_model']['params']

模型参数直接走签名默认值，全用默认时调用处不用再写，要改参数时按名传或在末尾按位置加：
    dp.solve(dp.FHN_model, (0., 50.), y0)
    dp.solve(dp.FHN_model, (0., 50.), y0, (0., 0.), 0.1)
"""

from .FHN import FHN_model, FHN_mag_model
from .HH import HH_model
from .HR import HR_model
from .Iz import Iz_model, spikes_eval_Iz
from .Lorenz import Lorenz_model
from .Rossler import Rossler_model
from .Rulkov import Rulkov_model
from .ML import ML_model
from .Huber_Braun import Huber_Braun_model
from .HP import HP_model
from .ZBKE import ZBKE_model
from .Duffing import forced_Duffing_model
from .vanderPol import forced_vanderPol_model
from .Chialvo import Chialvo_model
