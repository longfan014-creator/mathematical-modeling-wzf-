from matplotlib import font_manager
from ..paths import ROOT
from . import plot_style


def setup_fonts():
    path = ROOT / 'assets/fonts/FandolHei-Regular.otf'
    font_manager.fontManager.addfont(str(path))
    fallback = font_manager.FontProperties(fname=str(path)).get_name()
    plot_style._CJK_SANS = (fallback, *plot_style._CJK_SANS)
    return fallback
