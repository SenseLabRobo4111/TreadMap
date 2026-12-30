"""Where the person with the phone walks. camera_plan.py"""
import glob, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm; from matplotlib.patches import Polygon, Circle, FancyArrowPatch, Rectangle, Wedge
[fm.fontManager.addfont(f) for f in glob.glob(os.path.expanduser("~/.local/share/fonts/msttcore/arial*.ttf")) + [f for f in fm.findSystemFonts() if "NotoSansCJK" in f][:4]]
plt.rcParams.update({"font.family": ["Arial", "Noto Sans CJK SC", "Noto Sans CJK JP"], "font.size": 11.5, "axes.linewidth": 0}); INK, BLUE, G, RED = "#1B2430", "#1F5AA6", "#2A9D8F", "#C8553D"
f, a = plt.subplots(figsize=(11.2, 4.3)); f.subplots_adjust(0, 0, 1, 1); a.set_xlim(-.6, 21.8); a.set_ylim(-4.6, 4.0); a.set_aspect("equal"); a.axis("off"); a.add_patch(Rectangle((-.6, -4.6), 22.4, 8.6, color="#EEF1EA", zorder=0)); rng = np.random.default_rng(7)
from scipy.interpolate import PchipInterpolator
P = np.array([(1.0, .2), (5.0, 1.0), (9.0, -.5), (13.0, .9), (17., -.2), (20.3, .5)]); s = np.linspace(1, 20.3, 400); y = PchipInterpolator(P[:, 0], P[:, 1])(s); a.plot(s, y, color=G, lw=2.4, ls=(0, (5, 3)), zorder=3)
for u, v, r in ((3.0, 2.3, .45), (6.9, 2.2, .5), (8.9, 1.6, .42), (12.8, -1.5, .5), (15.4, 2.3, .4), (18.6, 1.9, .45)): t = np.linspace(0, 2*np.pi, 24); q = r*(1+.12*rng.normal(size=24)); a.add_patch(Polygon(np.c_[u+q*np.cos(t), v+q*np.sin(t)], fc="#8D96A3", ec="#5F6875", lw=.8, zorder=4))
def robot(x, y, r, s=1.):
    c, q = np.cos(r), np.sin(r); R = lambda P: np.asarray(P)@np.array([[c, q], [-q, c]])*s+[x, y]
    for v in (-.42, .27): a.add_patch(Polygon(R([(-.6, v), (.6, v), (.6, v+.15), (-.6, v+.15)]), fc="#3A4350", zorder=8))
    a.add_patch(Polygon(R([(-.52, -.28), (.52, -.28), (.52, .28), (-.52, .28)]), fc="#E9B44C", ec="#3A4350", lw=1, zorder=8)); a.add_patch(Polygon(R([(.2, -.17), (.46, -.17), (.46, .17), (.2, .17)]), fc="#3A4350", zorder=9))
k = 215; x0, y0 = s[k], y[k]; r = np.arctan2(y[k+4]-y[k-4], s[k+4]-s[k-4]); robot(x0, y0, r); C = np.array([x0-3.6, y0-2.35]); d = np.degrees(np.arctan2(y0-C[1], x0+1.6-C[0])); a.add_patch(Wedge(C, 9.2, d-33, d+33, fc=BLUE, alpha=.13, zorder=1))
a.add_patch(Circle(C, .36, fc=BLUE, zorder=8)); a.text(*C, "", zorder=9); a.annotate("", C+[.36, .24], (x0-.45, y0-.55), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1), zorder=9); a.text(C[0]+2.3, C[1]+.55, "3 to 5 m", ha="left", color=INK, fontsize=11.5)
a.text(C[0]-.6, C[1]-.05, "person with the phone, behind and to the side\n拿手机的人：斜后方，跟着走", ha="right", va="center", color=BLUE, fontweight="bold"); a.text(s[0]-.1, y[0]+.55, "start 起点", color=INK, ha="center"); a.add_patch(Circle((s[-1], y[-1]), .42, fc="white", ec=INK, lw=1.7, zorder=6)); a.text(s[-1], y[-1]-1.0, "goal 终点", color=INK, ha="center")
a.text(x0+4.6, -3.55, "robot and the ground ahead in the picture  车和前面的路都要拍进去", ha="center", va="center", color=BLUE, fontsize=11); a.text(x0+2.35, y0+1.35 if False else 3.35, "never in front of the robot  绝不走到车前面", ha="center", va="center", color=RED, fontweight="bold")
f.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_plan.png"), dpi=170)
