"""src/ と colab/ から index.html を組み立てる。使い方: python3 build.py"""
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import re,json,html
s=open('src/base.html',encoding='utf-8').read(); new=open('src/chapters.html',encoding='utf-8').read().replace('<!--END-->','<!--EXAM-->\n'+open('src/exam.html',encoding='utf-8').read()+'<!--END-->')
def r(a,b,n=None):
    global s
    c=s.count(a); assert c>0 and (n is None or c==n),(c,a[:80]); s=s.replace(a,b)
# --- cut new sections, pull translations
sec=dict(re.findall(r'<!--(\w+)-->\n(.*?)(?=<!--\w+-->)',new,re.S))
NEN=[]
def tr(h):
    def f(m):
        ja,en=m.group(3).split('¦¦'); NEN.append(en.strip()); 
        return f'<{m.group(1)}{m.group(2)} data-n="{len(NEN)-1}">{ja.strip()}</{m.group(1)}>'
    for t in 'b small a button span h1 h2 h3 h4 summary label li p div'.split():
        h=re.sub(r'<('+t+r')((?:\s[^<>]*)?)>((?:(?!<'+t+r'[\s>]|</'+t+r'>|¦¦).)*¦¦(?:(?!</'+t+r'>|¦¦).)*)</\1>' if t not in('b','a','span') else r'<('+t+r')((?:\s[^<>]*)?)>((?:(?!</?'+t+r'[\s>]|¦¦).)*¦¦(?:(?!</?'+t+r'[\s>]|¦¦).)*)</\1>',f,h,flags=re.S)
    return h
for k in sec:
    h=sec[k]
    # translate text nodes that sit next to element children (kpi, li) by wrapping
    h=re.sub(r'<div>([^<>¦]*)¦¦([^<>]*)<b id',r'<div><span>\1¦¦\2</span><b id',h)
    h=tr(h); assert '¦¦' not in h,(k,h[h.index('¦¦')-200:h.index('¦¦')+80])
    sec[k]=re.sub(r'@@(\w+)@@',lambda m:html.escape(open(f'colab/{m.group(1)}.py',encoding='utf-8').read().rstrip(),quote=False),h)
# --- drop replaced sections
def cut(i):
    global s
    a=s.index(f'<section id="{i}"'); b=s.index('</section>',a)+10; t=s[a:b]; s=s[:a]+'\0'+i+'\0'+s[b:]; return t
cut('top'); cut('nanogpt'); cnn=cut('cnn')
s=s.replace('\0top\0',sec['TOP']).replace('\0cnn\0',sec['WORDS'])
s=s.replace('\0nanogpt\0',sec['NANO']+sec['GEMMA']+sec['FILE']+sec['INSIDE']+cnn+sec['EXAM'])
# --- old wording, ja + en keys together
r('<small>第5章</small>CNN','<small>寄り道</small>CNN',2); r('<small>Chapter 5</small>CNN','<small>Side trip</small>CNN',1)
r('ノートブックでは手書き数字(MNIST)でそれを確かめ、学習されたカーネルを表示します。','この下の C.3 で、その様子をこのページの中で動かします。',2)
r('The notebook checks this on handwritten digits (MNIST) and shows the learned kernels.','You can watch this happen on this page in C.3 below.',1)
r('第8章とノートブックでは、この章の Attention を組み込んだ TinyGPT を作ります。','第8章では、この章の Attention を組み込んだ Transformer を、このページで学習させます。',2)
r('In Chapter 8 and the notebook we build TinyGPT, which includes this chapter’s Attention.','In Chapter 8 we train a Transformer that includes this chapter’s Attention, right on this page.',1)
r('bigram(第7章)','bigram(第7章)'); r('CNN(第5章)','CNN(寄り道)',2); r('CNN (Chapter 5)','CNN (side trip)',1)
r('これを<b>埋め込み</b>と呼びます。この章では','これが第5章の<b>埋め込み</b>です。この章では',2)
r('and it is called an <b>embedding</b>.','and it is the <b>embedding</b> from Chapter 5.',1)
lines=s.split('\n')
def ren(t): return re.sub(r'(?<![\d.\w−×])5\.([1-5])(?![\d%])',r'C.\1',t)
a=s.index('<section id="cnn"'); b=s.index('</section>',a); s=s[:a]+ren(s[a:b])+s[b:]
out=[]
for l in s.split('\n'):
    if l.startswith('const EN=') or l.lstrip().startswith('const HU='): l=ren(l)
    out.append(l)
s='\n'.join(out); assert 'C.1%' not in s
# nav
a=s.index('<a href="#top">目次</a>'); b=s.index('<button id="langbtn"'); s=s[:a]+s[b:]
# css
i=s.index('</style></head>'); s=s[:i]+open('src/chapters.css',encoding='utf-8').read()+open('src/exam.css',encoding='utf-8').read()+s[i:]
s=s.replace('<title>手でさわるLLM入門</title>','<title>手でさわるLLM入門</title>',1)
# routing block
a=s.index("/* ---------- page routing ---------- */"); b=s.index("const views=",a)
route=r"""/* ---------- page routing ---------- */
const CH=[['matrix2',LX('2×2行列で平面を動かす'),LX('格子の変形、det、行列のくり返しで描く模様と比較表'),TT('行列 2×2','Matrices 2×2')],['matrix3',LX('3×3行列で立体を動かす'),LX('立方体の変形、行列の積、4×4同次座標で貝殻や竜巻'),TT('行列 3×3','Matrices 3×3')],['grad',LX('微分と勾配降下法'),LX('接線、坂を下る玉、誤差逆伝播の計算グラフ'),TT('微分と勾配','Derivatives')],['layer',LX('層と活性化'),LX('W·x+b と ReLU で平面を折りたたむ'),TT('層と活性化','Layers')],
['words',TT('単語をベクトルにする','Words as vectors'),TT('トークン、意味の地図、類似度の採点とランキング、王様 − 男 + 女','Tokens, a map of meaning, similarity scores and rankings, king − man + woman'),TT('単語ベクトル','Word vectors')],['attn','Attention',LX('Query と Key で注目する単語を決める'),'Attention'],['gpt',TT('次の1文字を当てる','Guess the next character'),TT('直前の1文字だけを見る、最小の言語モデル','The smallest language model: it sees one previous character'),TT('最小の言語モデル','Smallest LM')],['nanogpt',TT('Transformer を学習させる','Train a Transformer'),TT('ブロックの中身、RoPE、文脈を引く回路が生まれる瞬間','Inside a block, RoPE, and the moment a lookup circuit appears'),'Transformer'],
['gemma',TT('いちばん小さい Gemma の設計図','Blueprint of the smallest Gemma'),TT('Gemma 3 270M:18層の地図、2億7千万個の内訳','Gemma 3 270M: a map of 18 layers, where 270 million numbers go'),'Gemma 270M'],['weights',TT('重みファイルを開く','Opening a weight file'),TT('safetensors ビューア、bfloat16、4ビット化','safetensors viewer, bfloat16, 4-bit rounding'),TT('重みファイル','Weight file')],['inside',TT('動いているモデルの中を見る','Watching a model think'),TT('ロジットレンズ、注目の地図、部品を止める実験','Logit lens, attention maps, switching parts off'),TT('中を見る','Inside')],['cnn','CNN',LX('畳み込み、学習していくCNN、カーネル編集、He初期化'),TT('寄り道 CNN','Side trip: CNN')],['exam',TT('合格証への修了試験','Final exam and certificate'),TT('章ごとの点数、PyTorch 実技の採点、合格証の発行と検証','Marks per chapter, PyTorch tasks, issuing and verifying certificates'),TT('修了試験','Final exam')]];
const NM=i=>i<11?TT('第'+(i+1)+'章','Chapter '+(i+1)):i===11?TT('寄り道','Side trip'):TT('仕上げ','Finish');
{const nv=document.querySelector('nav.scroll'),lb=$('#langbtn');lb.insertAdjacentHTML('beforebegin','<a href="#top">'+TT('目次','Contents')+'</a>'+CH.map((c,i)=>'<a href="#'+c[0]+'">'+(i<11?(i+1)+' ':'')+c[3]+'</a>').join(''))}
$('#cards').innerHTML=[[TT('第1部 道具をそろえる','Part 1: The tools'),TT('行列で動かし、微分で直し、折り曲げる','Move with matrices, correct with derivatives, fold'),0,4],[TT('第2部 言葉を計算する','Part 2: Computing with words'),TT('単語をベクトルにし、文脈を集め、次の1語を当てる','Turn words into vectors, gather context, guess the next word'),4,8],[TT('第3部 本物を開く','Part 3: Opening the real thing'),TT('Gemma 3 270M の設計図・重み・動いている途中の値','Gemma 3 270M: blueprint, weights, and values in motion'),8,11],[TT('寄り道','Side trip'),TT('学習で「見る目」が育つ様子を、画像で見る','See an eye for patterns grow, using images'),11,12],[TT('修了試験','Final exam'),TT('全11章で80点以上なら合格証','Score 80 or more in all 11 chapters'),12,13]].map(p=>'<h2 class="partt">'+p[0]+'</h2><p>'+p[1]+'</p><div class="cards">'+CH.slice(p[2],p[3]).map((c,k)=>'<a class="card" href="#'+c[0]+'"><b>'+NM(p[2]+k)+'</b><h3>'+c[1]+'</h3><p>'+c[2]+'</p></a>').join('')+'</div>').join('');
CH.forEach((c,i)=>{const sec=document.getElementById(c[0]),band=sec.querySelector('.band'),pg=document.createElement('nav');pg.className='pager';pg.setAttribute('aria-label',LX('前後の章'));
 const lk=(k,nx)=>k<0||k>=CH.length?'<a'+(nx?' class="nx"':'')+' href="#top"><small>'+(nx?TT('目次へ →','Contents →'):TT('← 目次','← Contents'))+'</small>'+LX('手でさわるLLM入門')+'</a>':'<a'+(nx?' class="nx"':'')+' href="#'+CH[k][0]+'"><small>'+(nx?'':'← ')+NM(k)+(nx?' →':'')+'</small>'+CH[k][1]+'</a>';pg.innerHTML=lk(i-1,false)+lk(i+1,true);band.appendChild(pg)});
"""
s=s[:a]+route+s[b:]
r("LX('第')+(i+1)+LX('章 ')+CH[i][1]","NM(i)+' '+CH[i][1]",1)
r("const subs=[...v.querySelectorAll('h3.sub')]","const subs=[...v.querySelectorAll('h3.sub')].filter(h=>v.id!=='top'&&!h.closest('.quiz,.ctest'))",1)
r(".split(':')[0]+'</button>'",".split(LANG==='en'?/[:?]/:/[::?]/)[0]+'</button>'",1)
i=s.index("/* ---------- page routing ---------- */"); s=s[:i]+open('src/chapters.js',encoding='utf-8').read()+open('src/exam.js',encoding='utf-8').read()+"\n"+s[i:]
# data + engine as own script before main script; en for new html
eng=open('src/tiny.js',encoding='utf-8').read()
data='<script>\nconst WVD='+open('src/word_vectors.json',encoding='utf-8').read()+';\nconst TPD='+open('src/tiny_weights.json',encoding='utf-8').read()+';\n'+eng+'</script>\n'
k=s.index('<script>\n{\nconst $='); s=s[:k]+data+s[k:]
nen='<script>if(LANG==="en"){const N='+json.dumps(NEN,ensure_ascii=False).replace('</','<\\/')+';document.querySelectorAll("[data-n]").forEach(e=>{e.innerHTML=N[+e.dataset.n]})}</script>\n'
k=s.index(data); s=s[:k]+nen+s[k:]
s=s.replace("#cards').innerHTML=CH","#cards').innerHTML=CH")
open('index.html','w',encoding='utf-8',newline='\n').write(s); print(len(s.encode()),len(NEN))
# 試験ノートブック(Colab 用)を exam.py から作る
cells=[c.split('\n',1) for c in open('colab/exam.py',encoding='utf-8').read().split('# %% ')[1:]]
nb={'cells':[],'metadata':{'colab':{'provenance':[]},'kernelspec':{'name':'python3','display_name':'Python 3'}},'nbformat':4,'nbformat_minor':0}
for t,c in cells:
    nb['cells']+=[{'cell_type':'markdown','metadata':{},'source':['### '+t]},{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':c.strip('\n').splitlines(True)}]
json.dump(nb,open('colab/exam.ipynb','w',encoding='utf-8',newline='\n'),ensure_ascii=False,indent=1)
