# ⑤ 途中の層の「いまの予想」と「どこを見たか」を取り出し、このページで見られる JSON にする
def inspect(prompt, topk=5):
    ids = tok(prompt, return_tensors='pt').input_ids.to(model.device)
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, output_attentions=True, use_cache=False)
        T = ids.shape[1]; names = [tok.decode([i]) for i in ids[0].tolist()]
        lens = []
        for l, h in enumerate(out.hidden_states):
            last = l == len(out.hidden_states) - 1
            z = head(h[0] if last else norm(h[0])).float()    # 最後の要素だけは norm 済み
            cap = getattr(text_cfg, 'final_logit_softcapping', None)
            if cap: z = cap * torch.tanh(z / cap)
            p, i = z.softmax(-1).topk(topk)
            lens.append([[[tok.decode([b]), round(a, 4)] for a, b in zip(pp, ii)] for pp, ii in zip(p.tolist(), i.tolist())])
    att = [[[[round(v, 3) for v in r[:t + 1]] for t, r in enumerate(hd)] for hd in a[0].float().tolist()] for a in out.attentions]
    rms = [[round(v, 3) for v in h[0].float().pow(2).mean(-1).sqrt().tolist()] for h in out.hidden_states]
    return dict(model=MODEL, tokens=names, lens=lens, att=att, rms=rms)

data = inspect('The capital of Japan is Tokyo. The capital of France is')          # 小さいモデルなので、学習量の多い英語で試す
for l in range(0, len(data['lens']), 3): print(l, data['lens'][l][-1][:3])        # 最後の位置の予想の変化
json.dump(data, open('gemma_inside.json', 'w'), ensure_ascii=False)
# from google.colab import files; files.download('gemma_inside.json')    ← ダウンロードして、このページで開く
