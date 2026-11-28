"""
Figure style: the paper's text font (Computer Modern, which Latin Modern reproduces) for all figure text and math.
"""
import matplotlib


def paper_style():
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "pdf.fonttype": 42,
    })
