"""Generator for the NeuralVol README banner (docs/images/neuralvol-banner.png).

Writes ``banner.html`` (an inline-SVG drawing: an implied-vol smile drawn as a neural network
over a surface wireframe, with the wordmark) next to this script. Render it at 2x with
Playwright, for example::

    python docs/brand/make_banner.py
    python -c "from playwright.sync_api import sync_playwright as s; p=s().start(); \
b=p.chromium.launch(); pg=b.new_page(viewport={'width':1600,'height':480}, device_scale_factor=2); \
pg.goto('file://' + __import__('os').path.abspath('docs/brand/banner.html')); pg.wait_for_timeout(800); \
pg.screenshot(path='docs/images/neuralvol-banner.png'); b.close(); p.stop()"
"""
W,H=1600,480
X0,X1=170,610
Ytop,Ybot=100,380
def v(x,lvl,cv): return lvl+0.48*cv*x*x-0.30*x
layers=[(0.10,0.80,0),(0.05,0.90,1),(0.0,1.0,2)]   # back -> front (front lowest vol on screen bottom)
allv=[v(i/30-1,l,c) for l,c,_ in layers for i in range(61)]
vmin,vmax=min(allv),max(allv)
def P(x,lvl,cv,depth):
    px=X0+50+(x+1)/2*(X1-X0-110)+depth*34
    py=Ybot-20-(v(x,lvl,cv)-vmin)/(vmax-vmin)*(Ybot-Ytop-110)-depth*42
    return px,py
xs=[i/30-1 for i in range(61)]
svg=[]
for i in range(0,61,6):
    pts=[P(xs[i],l,c,2-d) for l,c,d in layers]
    svg.append('<polyline points="'+" ".join(f"{a:.1f},{b:.1f}" for a,b in pts)+'" fill="none" stroke="#2a3b60" stroke-width="1.2"/>')
for l,c,d in layers:
    pts=[P(x,l,c,2-d) for x in xs]
    front=d==2
    svg.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a,b in pts)}" fill="none" stroke="{"url(#smile)" if front else "#4a6496"}" stroke-width="{4.5 if front else 2}" stroke-opacity="{1 if front else 0.45+0.25*d}" stroke-linecap="round" stroke-linejoin="round"/>')
    if front: nodes=[pts[i] for i in range(0,61,10)]
inputs=[(X0-50,Ytop+70+i*85) for i in range(3)]
edges="".join(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="url(#edge)" stroke-width="1.2"/>' for a in inputs for b in nodes)
nod="".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8.5" fill="#0b1220" stroke="#ffb86b" stroke-width="3"/>' for x,y in nodes)
inp="".join(f'<circle cx="{x}" cy="{y}" r="7.5" fill="#0b1220" stroke="#7aa2ff" stroke-width="2.5"/>' for x,y in inputs)
html=f'''<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:#0b1220}}
.wrap{{width:{W}px;height:{H}px;position:relative;overflow:hidden;background:radial-gradient(900px 420px at 28% 45%,#14254a 0%,#0b1220 65%);font-family:"Inter Display","Inter",sans-serif}}
svg{{position:absolute;left:0;top:0}}
.word{{position:absolute;left:720px;top:150px;color:#e8eefc;font-size:136px;letter-spacing:-4px;line-height:1}}
.a{{font-weight:300}} .b{{font-weight:700;background:linear-gradient(90deg,#ffb86b,#ff7a59);-webkit-background-clip:text;background-clip:text;color:transparent}}
.rule{{position:absolute;left:728px;top:298px;width:120px;height:3px;background:#ffb86b;border-radius:2px}}
.tag{{position:absolute;left:728px;top:318px;color:#8fa3c8;font:500 24px "JetBrains Mono",monospace}}
</style></head><body><div class="wrap"><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs><linearGradient id="smile" x1="0" x2="1"><stop offset="0" stop-color="#7aa2ff"/><stop offset="1" stop-color="#ffb86b"/></linearGradient>
<linearGradient id="edge" x1="0" x2="1"><stop offset="0" stop-color="#7aa2ff" stop-opacity="0.4"/><stop offset="1" stop-color="#ffb86b" stop-opacity="0.1"/></linearGradient></defs>
{edges}{"".join(svg)}{inp}{nod}</svg>
<div class="word"><span class="a">Neural</span><span class="b">Vol</span></div><div class="rule"></div>
<div class="tag">SPX implied-volatility surface forecasting</div></div></body></html>'''
open(__import__('pathlib').Path(__file__).with_name('banner.html'), 'w').write(html)
