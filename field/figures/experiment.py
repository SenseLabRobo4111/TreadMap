"""The experiment at a glance: what runs on the robot, three natural places with three routes each, one drive step by step, and how it is filmed. experiment.py"""
import glob, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm; from matplotlib.patches import Polygon, Circle, FancyBboxPatch, FancyArrowPatch, Wedge; from scipy.interpolate import splprep, splev
[fm.fontManager.addfont(f) for f in glob.glob(os.path.expanduser("~/.local/share/fonts/msttcore/arial*.ttf")) + [f for f in fm.findSystemFonts() if "NotoSansCJK" in f][:4]]
plt.rcParams.update({"font.family": ["Arial", "Noto Sans CJK SC", "Noto Sans CJK JP"], "font.size": 11}); INK, GREY, G, BLUE, RED = "#1B2430", "#5A6675", "#2A9D8F", "#1F5AA6", "#C8553D"; NET = [("TreadMap", "#1F5AA6", "我们"), ("Pi3X", "#3E9BB8", ""), ("MapAnything", "#7FB0D9", "")]; TONE = ["#1B2430", "#5E4FA2", "#B5402F"]
W, H = 11.2, 13.0; f = plt.figure(figsize=(W, H)); a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, W); a.set_ylim(0, H); a.axis("off"); rng = np.random.default_rng(11)
title = lambda y, t: a.text(.25, y, t, fontsize=13.5, fontweight="bold", color=INK, va="center")
box = lambda x, y, w, h, fc, ec="none", lw=1.2, z=2: a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=fc, ec=ec, lw=lw, zorder=z))
arrow = lambda p, q, c=INK, lw=1.8, z=3, m=15: a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=m, color=c, lw=lw, shrinkA=0, shrinkB=0, zorder=z))
def ring(x, y, r, rough=.12, n=90, k=6, sx=1., sy=1.):
    """closed line without corners, like a tree or a clearing from above"""
    t = np.linspace(0, 2*np.pi, n, endpoint=False); q = np.ones(n)
    for j in range(2, k+2): q += rough/j**.7*rng.normal()*np.cos(j*t+rng.random()*6.3)
    return np.c_[x+sx*r*q*np.cos(t), y+sy*r*q*np.sin(t)]
def robot(x, y, r=0., s=1., z=12):
    c, q = np.cos(r), np.sin(r); R = lambda P: np.asarray(P)@np.array([[c, q], [-q, c]])*s+[x, y]
    for v in (-.115, .075): a.add_patch(Polygon(R([(-.17, v), (.17, v), (.17, v+.04), (-.17, v+.04)]), fc="#3A4350", ec="none", zorder=z))
    a.add_patch(Polygon(R([(-.145, -.075), (.145, -.075), (.145, .075), (-.145, .075)]), fc="#E9B44C", ec="#3A4350", lw=.8, zorder=z)); a.add_patch(Polygon(R([(.06, -.045), (.13, -.045), (.13, .045), (.06, .045)]), fc="#3A4350", zorder=z+1))
def tree(x, y, r, z=9): a.add_patch(Polygon(ring(x+.03, y-.03, r, .10, k=9), fc="#3D4A3A", alpha=.18, zorder=z-1, ec="none")); a.add_patch(Polygon(ring(x, y, r, .12, k=11), fc="#7FA184", ec="#5B7D62", lw=.8, zorder=z)); a.add_patch(Polygon(ring(x-.15*r, y+.18*r, .58*r, .12, k=8), fc="#9DBB9C", ec="none", zorder=z)); a.add_patch(Circle((x, y), .17*r, fc="#6B5240", zorder=z))
def bush(x, y, r, z=9): [a.add_patch(Polygon(ring(x+u*r, y+v*r, w*r, .1, k=7), fc=c, ec="#6F8F57", lw=.6, zorder=z)) for u, v, w, c in ((-.35, 0, .62, "#A3BE83"), (.35, .1, .6, "#94B274"), (0, -.3, .5, "#AFC890"))]
def stone(x, y, r, z=9): P = ring(x, y, r, .16, k=5); a.add_patch(Polygon(P+[.02, -.02], fc="#3D4250", alpha=.18, ec="none", zorder=z-1)); a.add_patch(Polygon(P, fc="#99A1AC", ec="#69717D", lw=.8, zorder=z)); a.add_patch(Polygon(ring(x-.15*r, y+.2*r, .5*r, .1), fc="#B4BBC4", ec="none", zorder=z))
def curve(P, n=260): t, _ = splprep(np.array(P, float).T, s=0, k=3); return np.array(splev(np.linspace(0, 1, n), t)).T
def route(P, c, l=None, z=10, s=.8, lw=1.8):
    A, B = np.array(P[0]), np.array(P[1]); q = curve([A, A+(B-A)*.3, A+(B-A)*.65, B]+[np.array(v) for v in P[2:]]); a.plot(q[8:-6, 0], q[8:-6, 1], color="w", lw=lw+1.6, zorder=z-1, alpha=.8); a.plot(q[8:-6, 0], q[8:-6, 1], color=c, lw=lw, ls=(0, (4, 1.8)), zorder=z); l == "C" and robot(*A, np.arctan2(*(B-A)[::-1]), s+.15, 13)
    for u, v in P[2:-1]: a.add_patch(Circle((u, v), .05, fc="white", ec=c, lw=1.6, zorder=z+1))
    a.add_patch(Circle(P[-1], .125, fc="white", ec=c, lw=1.8, zorder=z+1)); l and a.text(P[-1][0], P[-1][1]-.005, l, fontsize=9, fontweight="bold", color=c, ha="center", va="center", zorder=z+2); return q
def l_at(q): d = q[9]-q[0]; d = d/np.hypot(*d); return q[0]-d*.33
def scatter(n, C, inside, size, draw, gap=.10, tries=6000):
    out = []
    for _ in range(tries):
        if len(out) == n: break
        i = rng.integers(len(inside)); p = inside[i]; r = size[0]+(size[1]-size[0])*rng.random()
        if np.hypot(*(C-p).T).min() > r+gap and all(np.hypot(*(p-o[:2])) > r+o[2]+.06 for o in TAKEN): out.append((*p, r)); TAKEN.append((*p, r)); draw(*p, r)
# 1 what runs on the robot
title(12.72, "1  On the robot  车上跑什么"); y0 = 10.95; h = 1.45
box(.25, y0, 2.25, h, "#F1F3F6"); a.text(1.375, y0+1.12, "camera, tracks, IMU", ha="center", va="center", fontsize=11.5, color=INK, fontweight="bold"); a.text(1.375, y0+.72, "相机、履带速度、惯导", ha="center", va="center", color=INK); robot(1.375, y0+.3, s=1.25)
box(3.05, y0-.04, 3.35, h+.08, "#EAF1FA", BLUE, 1.8); a.text(4.725, y0+1.22, "network: only this changes  只换这里", ha="center", va="center", fontsize=11.5, color=BLUE, fontweight="bold")
for k, (n, c, z) in enumerate(NET): box(3.2+k*1.055, y0+.22, .97, .62, c, z=4); a.text(3.685+k*1.055, y0+.53, n+("\n"+z if z else ""), ha="center", va="center", color="white" if k < 2 else INK, fontsize=9.6, fontweight="bold", zorder=5, linespacing=1.15)
box(6.95, y0, 1.75, h, "#F1F3F6"); a.text(7.825, y0+1.12, "planner  选路", ha="center", va="center", fontsize=11.5, color=INK, fontweight="bold")
for k in np.linspace(-.42, .42, 9): s = np.linspace(0, .62, 20); m = abs(k-.105) < .02; a.plot(7.825+k*s*s*2.4, y0+.14+s, color=BLUE if m else G, lw=3 if m else 1.1, zorder=4, solid_capstyle="round")
box(9.25, y0, 1.7, h, "#F1F3F6"); a.text(10.1, y0+1.12, "robot drives", ha="center", va="center", fontsize=11.5, color=INK, fontweight="bold"); a.text(10.1, y0+.72, "车自己开", ha="center", va="center", color=INK); robot(10.1, y0+.3, s=1.25)
for u, v in ((2.53, 3.02), (6.43, 6.92), (8.73, 9.22)): arrow((u, y0+h/2), (v, y0+h/2))
a.text(.27, 10.68, "The lidar only records the truth, no network sees it.  激光雷达只录标准答案，不给任何网络看。", color=GREY, fontsize=10.2, va="center")
# 2 the places
title(10.25, "2  Three natural places: one start, three routes  三个天然场地：同一个起点，三条路线")
PL = [("Place 1  firm ground, trees, stones", "场地 1  硬地，有树和石头", "#E3EADC", "#B9C8AC"), ("Place 2  soft: leaves, soil, sand, snow", "场地 2  软地：落叶、松土、沙、雪", "#F1E5C9", "#D8C08C"), ("Place 3  uneven: slopes and banks", "场地 3  有起伏：小坡、土坎", "#EFDFD0", "#D3B294")]
RT = [[[(-1.38, -.10), (-.98, -.06), (-.55, .55), (.15, .60), (.55, 1.12), (1.15, .95)], [(-1.38, -.10), (-.98, -.06), (-.35, -.12), (.25, .12), (.75, -.22), (1.42, .12)], [(-1.38, -.10), (-.98, -.06), (-.60, -.70), (.0, -.80), (.45, -.50), (.95, -1.05)]],
      [[(.05, -1.36), (.05, -.98), (-.55, -.62), (-.60, .0), (-1.18, .30), (-1.0, .85)], [(.05, -1.36), (.05, -.98), (.12, -.35), (-.15, .15), (.22, .62), (-.02, 1.18)], [(.05, -1.36), (.05, -.98), (.62, -.70), (.70, -.10), (1.22, .15), (1.02, .78)]],
      [[(1.40, .22), (1.0, .18), (.55, .72), (-.05, .55), (-.45, 1.05), (-1.05, .72)], [(1.40, .22), (1.0, .18), (.42, .10), (-.15, -.12), (-.75, .15), (-1.40, -.12)], [(1.40, .22), (1.0, .18), (.70, -.45), (.10, -.65), (-.35, -1.12), (-.98, -.88)]]]
START = [(-1.30, -.52, "center"), (.42, -1.30, "left"), (1.30, -.20, "center")]
for i, (e, z, fc, ec) in enumerate(PL):
    cx, cy = 1.95+i*3.65, 8.28; O = ring(cx, cy, 1.62, .11, n=160, k=5, sx=1.02, sy=.94); area = Polygon(O, closed=True, fc=fc, ec=ec, lw=1.6, zorder=1); a.add_patch(area); from matplotlib.path import Path
    pts = np.c_[cx-1.8+3.6*rng.random(5000), cy-1.7+3.4*rng.random(5000)]; ins = pts[Path(cx+(O-[cx, cy])*.88+[0, cy-cx]).contains_points(pts)] if False else pts[Path((O-[cx, cy])*.87+[cx, cy]).contains_points(pts)]; full = pts[Path((O-[cx, cy])*.96+[cx, cy]).contains_points(pts)]
    if i == 0: [a.plot([u-.02, u, u+.02], [v+.035, v, v+.035], color="#A9BC98", lw=.8, zorder=2) for u, v in full[:230]]
    if i == 1:
        for u, v in full[:330]: t = rng.random()*np.pi; a.plot([u-.028*np.cos(t), u+.028*np.cos(t)], [v-.028*np.sin(t), v+.028*np.sin(t)], color=["#D09A45", "#BF7F3A", "#DDB765"][rng.integers(3)], lw=2, alpha=.7, zorder=2, solid_capstyle="round")
    if i == 2:
        for u, v, r, sx, sy in ((-.55, .35, .82, 1.1, .75), (.72, -.35, .78, .9, .95)):
            B = ring(0, 0, r, .07, k=4, sx=sx, sy=sy)
            for q in (1, .76, .52, .28): a.add_patch(Polygon(B*q+[cx+u, cy+v], fc="#CF9B72", alpha=.17, ec="#B98A62", lw=.9, zorder=2))
        a.text(cx-.55, cy+.35, "", zorder=3)
    P = [[(cx+u, cy+v) for u, v in q] for q in RT[i]]; Q = [route(q, c, l) for q, c, l in zip(P, TONE, "ABC")]; C = np.concatenate(Q); u, v, w = START[i]; a.text(cx+u, cy+v, "start 起点", ha=w, va="center", fontsize=10.2, fontweight="bold", color=INK, zorder=14, path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=3, foreground=fc)]); TAKEN = [(cx+u+(.35 if w == "left" else 0)+o, cy+v, .16) for o in (-.25, 0, .25)]
    scatter((6, 2, 1)[i], C, ins, (.17, .24), tree); scatter((4, 3, 3)[i], C, ins, (.09, .13), stone, .07); scatter((3, 2, 2)[i], C, ins, (.10, .13), bush, .08)
    a.text(cx, 6.42, e, ha="center", va="center", fontsize=10.6, fontweight="bold", color=INK); a.text(cx, 6.14, z, ha="center", va="center", fontsize=10.8, color=INK)
a.text(W/2, 5.78, "A, B, C = goals 终点        small circles 小圆圈 = points on the way 途中的点        every route 20 to 40 m 每条 20 到 40 米", ha="center", va="center", fontsize=9.4, color=GREY)
# 3 one drive
title(5.34, "3  One drive  跑一次"); ST = [("put it on the mark", "摆在起点"), ("wait for READY", "等 READY，别碰"), ("hold the button", "按住按钮"), ("it drives alone", "车自己开"), ("arrived or stopped", "到了或停了"), ("answer the questions", "填结果")]
for k, (e, z) in enumerate(ST):
    x = .25+k*1.80; box(x, 4.27, 1.62, .78, "#EAF5F3" if k == 3 else "#F1F3F6", G if k == 3 else "none", 1.5); a.text(x+.81, 4.79, e, ha="center", va="center", fontsize=9.7, color=INK, fontweight="bold"); a.text(x+.81, 4.49, z, ha="center", va="center", fontsize=10, color=INK); k and arrow((x-.16, 4.66), (x-.02, 4.66), lw=1.2, m=10, z=5)
# 4 filming
title(3.86, "4  Filming: one person follows with a phone  拍视频：一个人拿手机跟拍"); O = ring(5.6, 1.83, 1.70, .055, n=240, k=7, sx=3.02, sy=.96); a.add_patch(Polygon(O, fc="#E3EADC", ec="#B9C8AC", lw=1.6, zorder=1)); from matplotlib.path import Path
pts = np.c_[.2+10.8*rng.random(6000), .1+3.5*rng.random(6000)]; full = pts[Path((O-[5.6, 1.83])*.96+[5.6, 1.83]).contains_points(pts)]; ins = pts[Path((O-[5.6, 1.83])*.86+[5.6, 1.83]).contains_points(pts)]; [a.plot([u-.02, u, u+.02], [v+.035, v, v+.035], color="#A9BC98", lw=.8, zorder=2) for u, v in full[:420]]
q = curve([(1.35, 1.35), (2.6, 2.35), (4.1, 2.15), (5.35, 1.75), (6.8, 2.35), (8.2, 1.55), (9.75, 2.1)], 400); a.plot(q[:, 0], q[:, 1], color="w", lw=4, alpha=.8, zorder=8); a.plot(q[:, 0], q[:, 1], color=G, lw=2.3, ls=(0, (4, 1.8)), zorder=9); a.add_patch(Circle(q[-1], .15, fc="white", ec=INK, lw=1.8, zorder=11)); a.text(q[-1][0]+.12, q[-1][1]+.34, "goal 终点", ha="center", va="center", color=INK, fontsize=10.5, zorder=12); a.text(1.42, 1.03, "start 起点", ha="center", va="center", color=INK, fontsize=10.5, zorder=12)
k = 205; X = q[k]; robot(*X, np.arctan2(*(q[k+4]-q[k-4])[::-1]), 1.75); M = X+[-1.15, -.92]; d = np.degrees(np.arctan2(X[1]-M[1]+.02, X[0]+.55-M[0])); a.add_patch(Wedge(M, 3.0, d-27, d+27, fc=BLUE, alpha=.15, zorder=3)); a.add_patch(Circle(M, .125, fc=BLUE, zorder=12)); a.add_patch(Circle(M+[0, -.0], .05, fc="w", zorder=13)); a.annotate("", M+[.14, .11], X+[-.30, -.24], arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2), zorder=12)
a.text(M[0]+.80, M[1]+.24, "3 to 5 m", color=INK, fontsize=10.5, va="center", zorder=12); a.text(M[0]-.22, M[1]+.02, "phone, behind and to the side\n手机：车的斜后方，跟着走", ha="right", va="center", color=BLUE, fontweight="bold", fontsize=10.5, zorder=12); a.text(7.1, .62, "robot and the ground ahead in the picture\n车和前面的路都拍进去", ha="left", va="center", color=BLUE, fontsize=10.2, zorder=12); a.text(6.35, 3.17, "never in front of the robot  绝不走到车前面", ha="left", va="center", color=RED, fontweight="bold", fontsize=10.5, zorder=12)
TAKEN = [(2.7, .92, .3), (3.4, .92, .3), (7.7, .62, .55), (8.7, .62, .55), (6.9, 3.17, .28), (7.9, 3.17, .28), (8.9, 3.17, .28), (5.2, 1.05, .25), (1.42, 1.03, .35), (9.87, 2.44, .32)]; C = np.concatenate([q, [M]]); scatter(5, C, ins, (.18, .24), tree, .14); scatter(4, C, ins, (.09, .13), stone, .12); scatter(3, C, ins, (.11, .14), bush, .12)
f.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment.png"), dpi=150)
