# encoding: utf-8
"""画图字体设置，一个函数让中文、英文数字、公式各用各的字体，任意混用。

在每个脚本开头调用一次即可，字体参数不传就用默认值，传了就覆盖：

    setup_plot_fonts()                          默认 Times 英文数字 + STIX 公式 + 中文
    setup_plot_fonts(math_font='cm')           公式字体换成 Computer Modern
    setup_plot_fonts(chinese_font='SimHei')    指定中文字体
    setup_plot_fonts(chinese_font=[])          纯英文数字，不挂中文

font.family 只挂实际使用的字体，英文数字命中 Times New Roman，中文命中第一个
可用的中文字体（它已覆盖全部常用汉字）。含 $ 的文本走 mathtext，公式内斜体、
粗体、花体由公式字体提供，公式外文字通过逐字符回退补丁处理，所以中文、
英文数字和公式写在同一文本也都正常，且公式变量保持真正的斜体。

输入参数名和返回字典的键名一一对应，顺序一致：english_font、chinese_font、
math_font。
"""

from matplotlib import _mathtext
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties, findfont, get_font
import matplotlib.pyplot as plt

# 英文数字衬线，按优先级探测
ENGLISH_FONT_CANDIDATES = [
    'Times New Roman', 'Times', 'STIXGeneral', 'DejaVu Serif',
]

# 中文，按各平台常见顺序，第一个命中的即实际使用字体
CHINESE_FONT_CANDIDATES = [
    'PingFang SC',        # macOS
    'Heiti SC',           # macOS
    'STHeiti',            # macOS
    'Microsoft YaHei',    # Windows
    'SimHei',             # Windows
    'Noto Sans CJK SC',   # Linux
    'Source Han Sans SC',
    'Arial Unicode MS',
]

# 默认公式字体，mathtext.fontset 可选 stix/cm/stixsans/dejavusans/dejavuserif
DEFAULT_MATH_FONT = 'stix'


def setup_plot_fonts(english_font=None, chinese_font=None, math_font=None):
    """设置画图字体，返回三类实际使用的字体名。

    参数
    ----
    english_font : str 或 None
        英文数字字体，放在 font.family 第一位，也用于公式外的英文数字。
        None 时从 ENGLISH_FONT_CANDIDATES 探测，默认 Times New Roman。
    chinese_font : str、list of str 或 None
        中文字体，单个名字或列表都行，取第一个实际使用的。None 时从
        CHINESE_FONT_CANDIDATES 自动探测；传空列表 [] 关闭中文。
    math_font : str 或 None
        公式字体，写进 mathtext.fontset，决定公式内斜体、粗体、花体。
        可选 stix、cm、stixsans、dejavusans、dejavuserif。None 时默认 'stix'。

    返回
    ----
    active_fonts : dict
        实际使用的字体名，键名与输入参数对应且顺序一致：'english_font'
        是英文数字字体，'chinese_font' 是中文字体（关闭时为 None），
        'math_font' 是公式字体。
    """
    # 英文数字字体：用户传入优先，否则探测
    if english_font is None:
        english_pool = _available(ENGLISH_FONT_CANDIDATES)
        english_font = english_pool[0] if english_pool else 'DejaVu Serif'

    # 中文字体：探测或用户输入，取第一个命中的
    if chinese_font is None:
        chinese_pool = _available(CHINESE_FONT_CANDIDATES)
        chinese_font = chinese_pool[0] if chinese_pool else None
    else:
        chinese_list = _as_list(chinese_font)
        chinese_font = chinese_list[0] if chinese_list else None

    # 公式字体：默认 stix
    if math_font is None:
        math_font = DEFAULT_MATH_FONT

    # 公式外文字逐字符回退补丁，只应用一次
    _apply_default_fallback()

    plt.rcParams['mathtext.fontset'] = math_font
    plt.rcParams['axes.unicode_minus'] = False

    # font.family 只挂实际使用的英文数字和中文
    family = [english_font]
    if chinese_font is not None:
        family.append(chinese_font)
    plt.rcParams['font.family'] = family

    return {'english_font': english_font,
            'chinese_font': chinese_font,
            'math_font': math_font}


# ============================================================
# 内部辅助函数
# ============================================================

# family 字体名到 FT2Font 的缓存
_family_font_cache = {}

# 已应用补丁的类
_patched_classes = set()


def _font_for_family(family_name):
    """按 family 名找到 FT2Font，结果缓存。"""
    if family_name not in _family_font_cache:
        path = findfont(FontProperties(family=family_name))
        _family_font_cache[family_name] = get_font(path)
    return _family_font_cache[family_name]


def _apply_default_fallback():
    """给公式外文字的 default 路径加逐字符回退，每个类只应用一次。

    含 $ 文本里公式外文字的 fontname 是 'default'，默认只解析成单个主字体，
    缺中文时变方块。这里在 default 字体缺字符时遍历 font.family 列表，
    找到含该字符的字体返回，使公式外中文和英文数字都能正确回退。
    UnicodeFonts 覆盖 stix 和 dejavu 系列，BakomaFonts 覆盖 cm，两者都要处理。
    """
    for font_class in (_mathtext.UnicodeFonts, _mathtext.BakomaFonts):
        if font_class in _patched_classes:
            continue

        original = font_class._get_glyph

        def _make_wrapper(orig):
            def _wrapper(self, fontname, inner_class, sym):
                if fontname == 'default':
                    try:
                        uniindex = _mathtext.get_unicode_index(sym)
                    except ValueError:
                        uniindex = None
                    if uniindex is not None:
                        for family_name in self.default_font_prop.get_family():
                            ft_font = _font_for_family(family_name)
                            if ft_font.get_char_index(uniindex) != 0:
                                return ft_font, uniindex, False
                return orig(self, fontname, inner_class, sym)
            return _wrapper

        font_class._get_glyph = _make_wrapper(original)
        _patched_classes.add(font_class)


def _available(candidates):
    """从候选里挑出当前系统真实安装的字体，保持候选顺序。"""
    names = {f.name for f in font_manager.fontManager.ttflist}
    return [name for name in candidates if name in names]


def _as_list(value):
    """把单个字体名包成列表，列表原样返回。"""
    if isinstance(value, str):
        return [value]
    return list(value)
