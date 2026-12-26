# ⑥ 部品を止めて、答えがどれだけ変わるかを測る(見るだけでなく「原因か」を確かめる)
prompt, answer = 'The capital of Japan is Tokyo. The capital of France is', ' Paris'
ids = tok(prompt, return_tensors='pt').input_ids.to(model.device)
aid = tok.encode(answer, add_special_tokens=False)[0]

def prob():
    with torch.no_grad(): return model(input_ids=ids, use_cache=False).logits[0, -1].float().softmax(-1)[aid].item()

def without_head(l, h):                               # 層 l のヘッド h の出力だけを 0 にする
    a = layers[l].self_attn; d = a.head_dim
    def hook(mod, args):
        x = args[0].clone(); x[..., h * d:(h + 1) * d] = 0; return (x,)
    k = a.o_proj.register_forward_pre_hook(hook)      # ヘッドを混ぜる行列 O の直前に割り込む
    try: return prob()
    finally: k.remove()

base_p = prob(); print(f'そのまま: {answer} = {base_p:.3f}')
H = text_cfg.num_attention_heads
drop = [(base_p - without_head(l, h), l, h) for l in range(len(layers)) for h in range(H)]
for d, l, h in sorted(drop, reverse=True)[:8]: print(f'層{l:2} ヘッド{h} を止めると {-d:+.3f}')

# ⑦ 方向を足して性格を変える(ステアリング):2つの文の途中の値の差を「方向」として足す
def hidden(text, l):
    with torch.no_grad(): return model(input_ids=tok(text, return_tensors='pt').input_ids.to(model.device), output_hidden_states=True, use_cache=False).hidden_states[l + 1][0, -1]
l = len(layers) // 2
direction = hidden('I am so happy. This is the best day of my life', l) - hidden('I am so sad. This is the worst day of my life', l)
def steer(text, strength, n=30):
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h + strength * direction.to(h.dtype)
        return (h, *out[1:]) if isinstance(out, tuple) else h
    k = layers[l].register_forward_hook(hook)
    try:
        i = tok(text, return_tensors='pt').to(model.device)
        return tok.decode(model.generate(**i, max_new_tokens=n, do_sample=False)[0][i.input_ids.shape[1]:], skip_special_tokens=True)
    finally: k.remove()
for s in (-1, 0, 1): print(s, steer('Today I went to the park and', s))
