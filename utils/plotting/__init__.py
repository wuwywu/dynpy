# encoding: utf-8
"""画图字体：一个函数配好中文、英文数字和公式的字体，三类任意混用。

    dp.plotting.setup_plot_fonts()      默认 Times 英文数字 + STIX 公式 + 中文
    dp.plotting.setup_plot_fonts(math_font='cm')

返回的字典给出三类实际使用的字体名，参数不传就用默认。
"""

from .fonts import setup_plot_fonts

__all__ = ['setup_plot_fonts']
