# 1.2 お絵描き:同じ行列を何度もかけると模様になる(Google Colab 用)
# このセルをそのまま実行すると、9パターンすべてが描かれます。
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import hsv_to_rgb

BG = '#0f1420'                                   # 背景色
PAL = ['#5b8def', '#ef6f9c', '#f2b84b', '#4fc4a0', '#b48cf2']   # 反復関数系の行列ごとの色

# ---------- 部品の行列 ----------
def R(deg):                     # θ 回す回転行列
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)],
                     [np.sin(t),  np.cos(t)]])

def D(e):                       # 横に e 倍
    return np.array([[e, 0.], [0., 1.]])

def make_M(th, r=1.0, e=1.0):   # M = D(e) · r R(θ) · D(e)⁻¹
    return D(e) @ (r * R(th)) @ np.linalg.inv(D(e))

# ---------- くり返し p ← M p のパターン ----------
# th: 回転角(度) r: 1回ごとの倍率 e: 楕円の伸ばし k: 万華鏡のコピー数
# dots: True なら点で描く seeds: 種(最初の点)のリスト
SPIRALS = {
    '渦巻き':     dict(title='Spiral',              th=9,     r=0.985, e=1.0, k=1, dots=False, seeds=[(4.5, 0), (-3, 3), (0, -4.2)]),
    '星':         dict(title='Star',                th=144,   r=0.994, e=1.0, k=1, dots=False, seeds=[(4.6, 0)]),
    'ひまわり':   dict(title='Sunflower',           th=137.5, r=1.008, e=1.0, k=1, dots=True,  seeds=[(0.08, 0)]),
    '花の万華鏡': dict(title='Flower kaleidoscope', th=23,    r=0.993, e=2.2, k=6, dots=False, seeds=[(4, 1), (2.5, -1)]),
    '楕円の年輪': dict(title='Elliptic rings',      th=6,     r=1.0,   e=2.6, k=1, dots=False, seeds=[(x, 0) for x in (1, 1.6, 2.2, 2.8, 3.4, 4, 4.6)]),
}

# ---------- 反復関数系 p ← M_i p のパターン ----------
# 1つの写像 = (a, b, c, d, e, f, 確率)
#   同次座標の行列 [[a, b, e], [c, d, f], [0, 0, 1]] を「確率」で選んでかける
IFS = {
    'シダ':   dict(title='Fern', box=(-2.6, 2.9, -0.2, 10.2), maps=[
        (0, 0, 0, .16, 0, 0, .01), (.85, .04, -.04, .85, 0, 1.6, .85),
        (.2, -.26, .23, .22, 0, 1.6, .07), (-.15, .28, .26, .24, 0, .44, .07)]),
    '三角形': dict(title='Triangle', box=(-.05, 1.05, -.05, .92), maps=[
        (.5, 0, 0, .5, 0, 0, 1/3), (.5, 0, 0, .5, .5, 0, 1/3), (.5, 0, 0, .5, .25, .433, 1/3)]),
    '竜':     dict(title='Dragon', box=(-.42, 1.22, -.4, .8), maps=[
        (.5, -.5, .5, .5, 0, 0, .5), (-.5, -.5, .5, -.5, 1, 0, .5)]),
    '結晶':   dict(title='Crystal', box=(-.05, 1.05, -.05, 1.05), maps=[
        (1/3, 0, 0, 1/3, 0, 0, .2), (1/3, 0, 0, 1/3, 2/3, 0, .2), (1/3, 0, 0, 1/3, 0, 2/3, .2),
        (1/3, 0, 0, 1/3, 2/3, 2/3, .2), (1/3, 0, 0, 1/3, 1/3, 1/3, .2)]),
}

def _ax(ax, size=6):
    if ax is None:
        _, ax = plt.subplots(figsize=(size, size))
    ax.set_facecolor(BG); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    return ax

def orbit(M, p, n=900):
    """p, Mp, M²p, … を返す。遠くへ飛ぶか 0 に潰れたら止める"""
    pts = [np.asarray(p, float)]
    for _ in range(n):
        q = M @ pts[-1]
        pts.append(q)
        if not (1e-3 < np.hypot(*q) < 60):
            break
    return np.array(pts)

def draw_spiral(name=None, th=9, r=0.985, e=1.0, k=1, dots=False, seeds=None,
                M=None, n=900, lim=5.3, ax=None, title=None, show=True):
    """くり返し p ← M p を描く。
    name を渡すとプリセット、M に 2×2 行列を渡すとその行列をそのまま使う"""
    if name is not None:
        cfg = dict(SPIRALS[name]); title = title or cfg.pop('title')
        th, r, e, k, dots, seeds = (cfg[x] for x in ('th', 'r', 'e', 'k', 'dots', 'seeds'))
    if seeds is None:
        seeds = [(4.5, 0), (-3, 3), (0, -4.2)]
    M = make_M(th, r, e) if M is None else np.asarray(M, float)
    ax = _ax(ax)
    hue0 = np.random.rand()
    for i, s in enumerate(seeds):
        pts = orbit(M, s, n)
        hues = (hue0 + i * 53 / 360 + np.arange(len(pts)) * 0.5 / 360) % 1
        cols = hsv_to_rgb(np.stack([hues, np.full_like(hues, .6), np.full_like(hues, .95)], 1))
        for j in range(k):                               # 万華鏡:回転行列で k 個にコピー
            P = pts @ R(360 * j / k).T
            if dots:
                ax.scatter(P[1:, 0], P[1:, 1], s=4, c=cols[1:], lw=0)
            else:
                seg = np.stack([P[:-1], P[1:]], 1)
                ax.add_collection(LineCollection(seg, colors=cols[1:], lw=1.2, alpha=.9))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(title or 'M = ' + np.array2string(M, precision=3).replace('\n', ''), fontsize=11)
    print('M =\n', np.round(M, 4), '\ndet =', round(np.linalg.det(M), 4), ' 固有値 =', np.round(np.linalg.eigvals(M), 4))
    if show: plt.show()
    return ax

def draw_ifs(name=None, maps=None, n=200_000, box=None, ax=None, title=None, show=True):
    """反復関数系 p ← M_i p を描く。maps に (a,b,c,d,e,f,確率) のリストを渡すと自作もできる"""
    if name is not None:
        cfg = IFS[name]; maps, box, title = cfg['maps'], cfg['box'], title or cfg['title']
    Ms = [np.array([[a, b, e], [c, d, f], [0, 0, 1]]) for a, b, c, d, e, f, _ in maps]
    prob = np.array([m[6] for m in maps], float); prob /= prob.sum()
    ks = np.random.choice(len(Ms), size=n + 20, p=prob)
    p = np.array([0., 0., 1.]); out = np.empty((n, 2))
    for t, kk in enumerate(ks):
        p = Ms[kk] @ p                                   # 選ばれた行列を1つかける
        if t >= 20: out[t - 20] = p[:2]                   # 最初の20点は捨てる
    ax = _ax(ax)
    ax.scatter(out[:, 0], out[:, 1], s=.15, c=[PAL[i % len(PAL)] for i in ks[20:]], lw=0)
    if box: ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    ax.set_title(title or 'IFS', fontsize=11)
    if show: plt.show()
    return ax

def draw_all():
    """1.2 の9パターンを一覧で描く"""
    names = list(SPIRALS) + list(IFS)
    fig, axs = plt.subplots(3, 3, figsize=(13, 13), facecolor=BG)
    for ax, nm in zip(axs.flat, names):
        if nm in SPIRALS: draw_spiral(nm, ax=ax, show=False)
        else:             draw_ifs(nm, ax=ax, show=False)
        ax.title.set_color('white')
    plt.tight_layout(); plt.show()

draw_all()

# ===== ここから下は自由に書き換えて遊ぶ =====
# 1つだけ大きく描く:
# draw_spiral('ひまわり')
# draw_ifs('シダ', n=500_000)
#
# 部品の値を変える(θ=72° → 5回で1周、r<1 で中心へ巻き込む、k=4 で4つにコピー):
# draw_spiral(th=72, r=0.99, e=1.5, k=4, seeds=[(4, 0), (3, 2)])
#
# 2×2 行列の数4つを直接書く:
# draw_spiral(M=[[0.9, -0.4], [0.45, 0.95]], seeds=[(4, 0)])
#
# 自作の反復関数系(例:4つの「半分に縮める」で正方形が埋まる):
# draw_ifs(maps=[(.5,0,0,.5,0,0,.25), (.5,0,0,.5,.5,0,.25), (.5,0,0,.5,0,.5,.25), (.5,0,0,.5,.5,.5,.25)], box=(0,1,0,1))
#
# スライダーで動かす(Colab ではそのまま動きます):
# from ipywidgets import interact
# interact(lambda th=23.0, r=0.993, e=2.2, k=6: draw_spiral(th=th, r=r, e=e, k=k, seeds=[(4, 1), (2.5, -1)]),
#          th=(-180.0, 180.0, 0.5), r=(0.95, 1.02, 0.001), e=(0.3, 3.0, 0.05), k=(1, 12))
