# %% 準備:このセルはそのまま実行(名前と受験番号だけ、ページの「修了試験」と同じものに書き換える)
NAME = 'ここに名前'
ID = 'ここに受験番号'

import torch, math, json, base64, unicodedata
import torch.nn as nn, torch.nn.functional as F
assert ID != 'ここに受験番号', 'NAME と ID を書き換えてください'
KEY = unicodedata.normalize('NFC', NAME).strip() + '|' + ID.strip().upper()

def _hash(s):
    h = 2166136261
    for b in s.encode(): h = (h ^ b) * 16777619 & 0xffffffff
    return h
def _rng(s):                                          # ページと同じ乱数(mulberry32)
    st = [_hash(KEY + '|' + s)]
    def r():
        st[0] = (st[0] + 0x6D2B79F5) & 0xffffffff; a = st[0]
        t = (a ^ a >> 15) * (1 | a) & 0xffffffff
        t = (t + ((t ^ t >> 7) * (61 | t) & 0xffffffff) & 0xffffffff) ^ t
        return ((t ^ t >> 14) & 0xffffffff) / 4294967296
    return r
def _rd(r, a, b, k=2): return math.floor((a + (b - a) * r()) * 10 ** k + .5) / 10 ** k
def _mat(r, n, m, a=-1, b=1, k=2): return [[_rd(r, a, b, k) for _ in range(m)] for _ in range(n)]
def _pick(r, a, n):
    a = list(a); return [a.pop(math.floor(r() * len(a))) for _ in range(n)]
T = lambda x: torch.tensor(x, dtype=torch.float32)

ANS = {}
def put(ch, **kw):                                    # 答えを登録する。形が違えばここで止まる
    shapes = {1: dict(M=(2, 2), p=(2,)), 2: dict(A=(3, 3), x=(3,)), 3: dict(grad=(2,), w=(2,)),
              4: dict(W1=(16, 2), b1=(16,), W2=(2, 16), b2=(2,)), 5: dict(most=(2,), least=(2,), top10=(10,)),
              6: dict(att=(2, 6, 6), out=(6, 8)), 7: dict(table=(8, 8)), 9: dict(total=(), mb=()),
              10: dict(biggest=(), rowmean=(), qerr=()), 11: dict(intact=(), off=(8,))}
    D = 32
    shapes[8] = {'embed': (17, D), 'norm': (D,), **{f'{l}.{k}': s for l in (0, 1) for k, s in dict(
        norm1=(D,), q=(D, D), k=(D, D), v=(D, D), o=(D, D), norm2=(D,), up=(96, D), down=(D, 96)).items()}}
    want = shapes[ch]; assert set(kw) == set(want), f'必要なのは {list(want)}'
    out = {}
    for k, v in kw.items():
        v = torch.as_tensor(v).detach().cpu().double().float()
        assert tuple(v.shape) == want[k], f'{k} の形は {want[k]} です(いまは {tuple(v.shape)})'
        out[k] = dict(s=list(v.shape), b=base64.b64encode(v.contiguous().numpy().tobytes()).decode())
    ANS[str(ch)] = out; print(f'第{ch}章 登録しました')
def save(path='answers.json'):
    json.dump(dict(v=1, name=NAME, id=ID, practical=ANS), open(path, 'w'), ensure_ascii=False); print(path, '章:', ', '.join(ANS))

# %% 第1章:点の動きから、行列を逆算する
r = _rng('1')
while True:
    P = _mat(r, 2, 2, -3, 3)                          # 列 = もとの点2つ
    if abs(P[0][0] * P[1][1] - P[0][1] * P[1][0]) > 2: break
_M = _mat(r, 2, 2, -2, 2)
P = T(P); Q = T(_M) @ P                               # Q = M @ P。M を P と Q から求める
theta, rr, n = _rd(r, 10, 60, 1), _rd(r, .95, .99, 3), 20 + math.floor(r() * 30)
print('P =', P, '\nQ =', Q, f'\n{theta}° 回して {rr} 倍する行列を {n} 回、点 (4, 0) にかける')
del _M
# --- ここを書く:M(2×2)と、くり返した後の点 p(2個)。Q や P を見て手で書かず、計算で出すこと ---
# put(1, M=..., p=...)

# %% 第2章:200個の点から、3×3行列を推定する
r = _rng('2')
_A = _mat(r, 3, 3, -2, 2)
X = T(_mat(r, 200, 3, -2, 2)); Y = X @ T(_A).T + T(_mat(r, 200, 3, -.05, .05, 3))    # 少しノイズ入り
while True:
    B1, B2 = _mat(r, 3, 3, -2, 2), _mat(r, 3, 3, -2, 2)
    if abs(torch.det(T(B1)).item()) > 1 and abs(torch.det(T(B2)).item()) > 1: break
B1, B2, y = T(B1), T(B2), T([_rd(r, -5, 5) for _ in range(3)])
del _A
# --- ここを書く:Y ≈ X @ A.T になる A(3×3)と、「先に B1、次に B2 をかけると y になる」点 x(3個) ---
# put(2, A=..., x=...)

# %% 第3章:微分と勾配降下
r = _rng('3')
a, b, e = _rd(r, .5, 1.5), _rd(r, .5, 1.5), _rd(r, .3, .9)
c, d = _rd(r, -2, 2), _rd(r, -2, 2)
w0 = T([_rd(r, -2, 2), _rd(r, -2, 2)])
f = lambda w: a * (w[0] - c) ** 2 + b * (w[1] - d) ** 2 + e * torch.sin(w[0]) * w[1]
print('出発点', w0, 'その損失', f(w0))
# --- ここを書く:w0 での勾配 grad(2個)と、学習率 0.05 でちょうど15歩進んだ後の w(2個) ---
# put(3, grad=..., w=...)

# %% 第4章:折り曲げないと分けられないデータを、MLP で分ける
r = _rng('4')
_cx, _cy, _rad = _rd(r, -.5, .5), _rd(r, -.5, .5), _rd(r, 1.1, 1.35)
X4 = T(_mat(r, 1000, 2, -2, 2, 3))
y4 = (((X4[:, 0] - _cx) ** 2 + (X4[:, 1] - _cy) ** 2) < _rad ** 2).long()
del _cx, _cy, _rad
# --- ここを書く:nn.Linear(2, 16) → ReLU → nn.Linear(16, 2) を学習させ、重みを提出 ---
#     採点は、ここにない2000個の点で行う(両クラスの正解率の平均が95%以上で満点)
# put(4, W1=..., b1=..., W2=..., b2=...)

# %% 第5章:似ているもの・似ていないものを探す
r = _rng('5')
E = T(_mat(r, 40, 8)); query = math.floor(r() * 40)
print('40語 × 8個の数。ランキングを作る語は', query, '番')
# --- ここを書く:コサイン類似度で most = いちばん似ている2語の番号、least = いちばん似ていない2語の番号、
#     top10 = query 番に似ている順の10語の番号(query 自身は除く) ---
# put(5, most=..., least=..., top10=...)

# %% 第6章:因果マスク付き・2ヘッドの Attention を自分で書く
r = _rng('6')
x6 = T(_mat(r, 6, 8)); WQ, WK, WV, WO = (T(_mat(r, 8, 8)) for _ in range(4))
# --- ここを書く:Q = x6 @ WQ(K、V も同様)を前半4個・後半4個の2ヘッドに分け、√4 で割って softmax。
#     ヘッドの出力を横につなげて @ WO。残差接続・正規化・位置情報はなし ---
# put(6, att=..., out=...)                            # att は (ヘッド, 見る側, 見られる側)

# %% 第7章:bigram を学習させる
r = _rng('7')
_nx = _pick(r, range(8), 8); text = [math.floor(r() * 8)]
while len(text) < 400: text.append(_nx[text[-1]] if r() < .7 else math.floor(r() * 8))
text = torch.tensor(text); del _nx
# --- ここを書く:8×8 の表(logits。行 = 直前の文字)を、交差エントロピーが下がるように学習させる ---
#     採点は「理論上の下限」にどこまで近いか
# put(7, table=...)

# %% 第8章:自分専用の TinyGPT を学習させる(第8章のコードを土台に)
r = _rng('8')
AN = ['ねこは', 'いぬは', 'くまは', 'とりは', 'さるは', 'うさぎは']; FD = ['さかな', 'にく', 'はちみつ', 'むし', 'バナナ', 'にんじん']
VO = AN + FD + ['が', 'すき', '。', 'を', 'たべた']
TOKEN = dict(zip(VO, _pick(r, range(17), 17)))        # トークン番号は人によって違う
print(TOKEN)
# --- ここを書く:第8章の TinyGPT(D=32、4ヘッド、2層、MLP 96)を、この TOKEN の番号で学習させる ---
#     文の形は第8章の story() と同じ(2匹、食べた文4つ)。採点は、見たことのない文で好物を当てた率(90%以上で満点)
# w = {k: v for k, v in model.state_dict().items()}   # 名前と形はこれで確かめる
# put(8, **{'embed': ..., 'norm': ..., '0.norm1': ..., '0.q': ..., })   # 0. と 1. が層。必要な名前は put が教える

# %% 第9章:設計図から、数の個数を数える
r = _rng('9'); ch = lambda a: a[math.floor(r() * len(a))]
cfg = dict(V=ch([32000, 64000, 128000]), D=ch([256, 384, 512, 768]), L=4 + math.floor(r() * 17), H=ch([2, 4, 8]), hd=ch([32, 64, 128]), FF=ch([1024, 1536, 2048, 3072]))
print(cfg)
# --- ここを書く:Gemma 3 270M と同じ作りのモデルの数の合計 total と、4ビット化した大きさ mb(MB = 100万バイト) ---
#     1層 = Q(D→H*hd)、K と V(各 D→hd)、O(H*hd→D)、gate・up(D→FF)、down(FF→D)、
#           正規化 D が4個、q_norm と k_norm(各 hd)。ほかに最後の正規化 D と、入口・出口で共用の埋め込み表 V×D。バイアスなし。
#     4ビット化 = 全部の数を4ビットにし、32個ごとに2バイトの目盛りを足す
# put(9, total=..., mb=...)

# %% 第10章:重みファイルを読む
r = _rng('10')
from safetensors.torch import save_file
_t = {}
for nm in _pick(r, ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj'], 5):
    sc, rows = _rd(r, .1, 3), 8 + 4 * math.floor(r() * 4)
    _t[f'layers.0.{nm}.weight'] = T([[(r() - .5) * sc for _ in range(64)] for _ in range(rows)]).to(torch.bfloat16)
save_file(_t, 'exam.safetensors')
target, row_i = sorted(_t)[math.floor(r() * 5)], math.floor(r() * 8); del _t
print('exam.safetensors を開く。調べる行列は', target, '、行は', row_i, '番(0から)')
# --- ここを書く:biggest = 絶対値がいちばん大きい数を持つ行列の番号(名前を sorted で並べた順、0から)、
#     rowmean = target の row_i 行目の平均、
#     qerr = target を行の順に32個ずつ4ビット(−7〜7)に丸めたときのずれ √(Σ(元−丸め)² ÷ Σ元²)---
# put(10, biggest=..., rowmean=..., qerr=...)

# %% 第11章:自分のモデルのヘッドを1つずつ止める(第8章を提出してから)
r = _rng('11')
def _story():
    a, x = _pick(r, AN, 2), _pick(r, FD, 2); s = [t for i in (0, 1) for t in (a[i], x[i], 'が', 'すき', '。')]
    for _ in range(4):
        i = math.floor(r() * 2); s += [a[i], x[i], 'を', 'たべた', '。']
    return [TOKEN[t] for t in s]
stories = torch.tensor([_story() for _ in range(60)])  # 60文 × 30トークン
# --- ここを書く:stories の「〜を たべた」の好物(各文4か所、240問)を1位で当てた率を測る。
#     intact = そのまま、off = 層0ヘッド0, 層0ヘッド1, …, 層1ヘッド3 の順に、1つだけ出力を0にしたとき(8個)---
# put(11, intact=..., off=...)

# %% 提出ファイルを作る(途中の章まででもよい。何度でも作り直せる)
save()
# from google.colab import files; files.download('answers.json')    ← ページの「修了試験」で開く
