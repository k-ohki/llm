# TinyGPT:このページの小さな Transformer と同じ構造を PyTorch で(Colab・CPUで約1〜2分)
import torch, torch.nn as nn, torch.nn.functional as F, random
torch.manual_seed(1); random.seed(1)
AN = ['ねこは', 'いぬは', 'くまは', 'とりは', 'さるは', 'うさぎは']
FD = ['さかな', 'にく', 'はちみつ', 'むし', 'バナナ', 'にんじん']
VO = AN + FD + ['が', 'すき', '。', 'を', 'たべた']; ID = {w: i for i, w in enumerate(VO)}
V, D, H, L, TM = len(VO), 32, 4, 2, 40

def story(n=2, q=4):                                  # 誰が何を好きかは毎回ランダム
    a, x = random.sample(AN, n), random.sample(FD, n)
    s = [t for i in range(n) for t in (a[i], x[i], 'が', 'すき', '。')]
    for _ in range(q):
        i = random.randrange(n); s += [a[i], x[i], 'を', 'たべた', '。']
    return [ID[t] for t in s]

def rope(x):                                          # 位置に応じて2個ずつの組を回転(第1章の回転行列)
    T, d = x.shape[-2], x.shape[-1]
    ang = torch.arange(T)[:, None] / 4 ** (torch.arange(0, d, 2) / d)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1).flatten(-2)

class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        s.q, s.k, s.v, s.o = (nn.Linear(D, D, bias=False) for _ in range(4))
        s.up, s.down = nn.Linear(D, 96, bias=False), nn.Linear(96, D, bias=False)
    def forward(s, x):
        B, T, _ = x.shape; h = s.n1(x)
        q, k, v = (f(h).view(B, T, H, D // H).transpose(1, 2) for f in (s.q, s.k, s.v))
        att = rope(q) @ rope(k).transpose(-1, -2) / (D // H) ** 0.5        # 第6章
        att = att.masked_fill(torch.ones(T, T).triu(1).bool(), float('-inf')).softmax(-1)
        s.att = att.detach()                                               # あとで見るために保存
        x = x + s.o((att @ v).transpose(1, 2).reshape(B, T, D))            # 残差接続
        return x + s.down(F.relu(s.up(s.n2(x))))                           # 第4章の行列+ReLU

class TinyGPT(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(V, D); nn.init.normal_(s.emb.weight, std=.2)
        s.blocks, s.norm = nn.ModuleList(Block() for _ in range(L)), nn.RMSNorm(D)
    def forward(s, i):
        x = s.emb(i)
        for b in s.blocks: x = b(x)
        return s.norm(x) @ s.emb.weight.T             # 埋め込み表を出口でも使い回す

model = TinyGPT(); opt = torch.optim.Adam(model.parameters(), lr=5e-3, betas=(.9, .99))
for step in range(1, 1501):
    b = torch.tensor([story() for _ in range(32)])
    loss = F.cross_entropy(model(b[:, :-1]).flatten(0, 1), b[:, 1:].flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 250 == 0: print(step, round(loss.item(), 3))

p = 'ねこは さかな が すき 。 いぬは にく が すき 。 ねこは'.split()
prob = model(torch.tensor([[ID[t] for t in p]]))[0, -1].softmax(-1)
print({VO[i]: round(prob[i].item(), 3) for i in prob.topk(3).indices.tolist()})      # さかな が1位
print('層2の最後の行(どこを見たか):')
for h in range(H): print(h, {p[j] + str(j): round(w, 2) for j, w in enumerate(model.blocks[1].att[0, h, -1].tolist()) if w > .15})
