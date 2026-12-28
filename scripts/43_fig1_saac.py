"""Fig. 1: the frozen source model, the SAAC adaptation weight and the joint update, drawn at printed size (7.16 in).

Schematic: the weight curves are Eq. (4), w = kappa_U^2 / (kappa_U^2 + SE^2), for three example SE values; all other curves are
illustrations and no study result is plotted. The colours of the brain map only separate Desikan-Killiany regions.
Brain images: MiND raw T1 (OpenNeuro ds007857, CC0), three sagittal slices of one participant. Region outlines: ggseg (MIT).
Typeface: Roboto Serif (OFL). The style follows the PaperDraw guide (github.com/xzx34/PaperDraw).

Needs Google Chrome or Chromium, `pip install playwright pillow` and, in the repository root, `npm install katex@0.19.4`.
    python scripts/43_fig1_saac.py [output.pdf]        (set CHROME to the browser path if it is not found)
"""
import sys, os, shutil
import json, base64, re, math, io
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A=json.load(open(ROOT+'/braintab_xc/brain_atlas_ggseg.json'))['dk']
F=ROOT+'/scripts/fig1_assets/'
LOBE={'temporal':['bankssts','entorhinal','fusiform','inferiortemporal','middletemporal','parahippocampal','superiortemporal','temporalpole','transversetemporal'],
'parietal':['inferiorparietal','postcentral','precuneus','superiorparietal','supramarginal'],
'occipital':['cuneus','lateraloccipital','lingual','pericalcarine'],
'cingulate':['caudalanteriorcingulate','isthmuscingulate','posteriorcingulate','rostralanteriorcingulate']}
def lobe(r):
    for k,v in LOBE.items():
        if r in v: return k
    return 'insula' if r=='insula' else 'frontal'
def bb(txt):
    n=[float(x) for x in re.findall(r'-?\d+\.?\d*(?:e-?\d+)?',txt)]
    return min(n[0::2]),min(n[1::2]),max(n[0::2]),max(n[1::2])
def cortex(x,y,w,view,pal,edge='#fff',lw=.45):
    """ggseg Desikan-Killiany outlines, left hemisphere; view = lateral or medial; regions shaded by lobe (parcellation, not data)."""
    o=A[view+'_left']; x0,y0,x1,y1=bb(o); s=w/(x1-x0); out=[]
    for f,t in A.items():
        if not f.endswith('_left') or f.startswith(('lateral_','medial_')): continue
        r=f[:-5]
        for sub in re.findall(r'M[^M]*',t):
            a,b,c,d=bb(sub)
            if a>=x0-3 and c<=x1+3 and b>=y0-3 and d<=y1+3:
                k=lobe(r); sh=pal[k]; out.append(f'<path d="{sub}" fill="{sh[hash_(r)%len(sh)]}" stroke="{edge}" stroke-width="{lw/s:.2f}"/>')
    return f'<g transform="translate({x-x0*s:.2f},{y-y0*s:.2f}) scale({s:.4f})"><path d="{o}" fill="#ECECEC" stroke="#8d8d8d" stroke-width="{.5/s:.2f}"/>{"".join(out)}</g>', (y1-y0)*s
def hash_(r): return sum(map(ord,r))
def img(p):
    im=Image.open(p).convert('L'); b=io.BytesIO(); im.save(b,'PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode(), im.width/im.height
class Fig:
    def __init__(s,W,H,ink): s.W,s.H,s.ink=W,H,ink; s.g=[]; s.t=[]; s.defs=''
    def raw(s,x): s.g.append(x)
    def rect(s,x,y,w,h,f='none',st='none',lw=.8,r=4,dash=''): s.raw(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{st}" stroke-width="{lw}" stroke-dasharray="{dash}"/>')
    def line(s,pts,c,lw=1,dash='',arrow=False,fill='none',op=1):
        d='M'+' L'.join(f'{a:.2f},{b:.2f}' for a,b in pts)
        s.raw(f'<path d="{d}" fill="{fill}" stroke="{c}" stroke-width="{lw}" stroke-dasharray="{dash}" stroke-linejoin="round" stroke-linecap="{"butt" if dash or arrow else "round"}" opacity="{op}"/>')
        if arrow: s.head(pts[-2],pts[-1],c,lw)
    def head(s,p,q,c,lw=1,z=5.2):
        a=math.atan2(q[1]-p[1],q[0]-p[0]); z=z+lw; P=[(q[0]+math.cos(a)*1.2,q[1]+math.sin(a)*1.2)]
        for d in(2.75,-2.75): P.append((q[0]+z*math.cos(a+d),q[1]+z*math.sin(a+d)))
        P.insert(2,(q[0]-z*.62*math.cos(a),q[1]-z*.62*math.sin(a)))
        s.raw('<path d="M'+' L'.join(f'{u:.2f},{v:.2f}' for u,v in P)+f' Z" fill="{c}"/>')
    def arrow(s,pts,c,lw=1.1,r=5):
        # orthogonal path with rounded corners, straight end
        (x0,y0)=pts[0]; d=f'M{x0},{y0}'
        for i in range(1,len(pts)-1):
            p,q,n=pts[i-1],pts[i],pts[i+1]
            def to(u,v): 
                L=math.hypot(v[0]-u[0],v[1]-u[1]); k=min(r,L/2)/L; return u[0]+(v[0]-u[0])*k,u[1]+(v[1]-u[1])*k
            a=to(q,p);b=to(q,n); d+=f' L{a[0]:.2f},{a[1]:.2f} Q{q[0]},{q[1]} {b[0]:.2f},{b[1]:.2f}'
        q,p=pts[-1],pts[-2]; L=math.hypot(q[0]-p[0],q[1]-p[1]); e=(q[0]-(q[0]-p[0])/L*3.5,q[1]-(q[1]-p[1])/L*3.5)
        s.raw(f'<path d="{d} L{e[0]:.2f},{e[1]:.2f}" fill="none" stroke="{c}" stroke-width="{lw}"/>'); s.head(p,q,c,lw)
    def circ(s,x,y,r,f,st='none',lw=.8): s.raw(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{f}" stroke="{st}" stroke-width="{lw}"/>')
    def image(s,p,x,y,w,st='#fff',lw=.8):
        u,a=img(p); h=w/a; s.raw(f'<image href="{u}" x="{x}" y="{y}" width="{w}" height="{h:.2f}" preserveAspectRatio="none"/>'); s.rect(x,y,w,round(h,2),'none',st,lw,0); return h
    def T(s,x,y,h,fs=7.2,c=None,a='c',cls='',st=''):
        tx={'c':'-50%','l':'0','r':'-100%'}[a]
        h=re.sub(r'\$([^$]+)\$',lambda m:f'<span class="m">{m.group(1)}</span>',h)
        if 'ROT' in st: st=st.replace('ROT','transform:translate(-50%,-50%) rotate(-90deg)')
        s.t.append(f'<div class="t {cls}" style="left:{x/100}in;top:{y/100}in;transform:translate({tx},-50%);font-size:{fs}pt;color:{c or s.ink};{st}">{h}</div>')
    def html(s):
        ff=''.join(f'@font-face{{font-family:RS;src:url(file://{F}RobotoSerif-{n}.ttf);font-weight:{w};font-style:{i}}}' for n,w,i in(('Regular',400,'normal'),('SemiBold',600,'normal'),('Bold',700,'normal'),('Italic',400,'italic'),('BoldItalic',700,'italic')))
        return f'''<!doctype html><meta charset=utf8><link rel=stylesheet href="file://{ROOT}/node_modules/katex/dist/katex.min.css"><script src="file://{ROOT}/node_modules/katex/dist/katex.min.js"></script>
<style>{ff}@page{{size:{s.W/100}in {s.H/100}in;margin:0}}*{{margin:0;padding:0}}body{{width:{s.W/100}in;height:{s.H/100}in;position:relative;background:#fff;font-family:RS;overflow:hidden}}
svg.b{{position:absolute;left:0;top:0}}.t{{position:absolute;white-space:nowrap;line-height:1.28;text-align:center}}.b{{font-weight:700}}.sb{{font-weight:600}}.i{{font-style:italic}}.l{{text-align:left}}.katex{{font-size:1.12em!important;line-height:1!important}}
</style><svg class=b width="{s.W/100}in" height="{s.H/100}in" viewBox="0 0 {s.W} {s.H}"><defs>{s.defs}</defs>{"".join(s.g)}</svg>{"".join(s.t)}
<script>document.querySelectorAll('.m').forEach(e=>katex.render(e.textContent,e,{{throwOnError:true,displayStyle:false}}))</script>'''
def render(fig, out):
    from playwright.sync_api import sync_playwright
    tmp = os.path.join(ROOT, ".fig1_tmp.html"); open(tmp, "w", encoding="utf8").write(fig.html())
    exe = os.environ.get("CHROME") or next((p for p in map(shutil.which, ("google-chrome", "chromium", "chromium-browser", "chrome")) if p), None)
    err = []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe); pg = b.new_page(); pg.on("pageerror", lambda e: err.append(str(e)))
        pg.goto("file://" + tmp); pg.evaluate("document.fonts.ready"); pg.wait_for_timeout(400)
        pg.pdf(path=out, width=f"{fig.W/100}in", height=f"{fig.H/100}in", print_background=True, page_ranges="1"); b.close()
    os.remove(tmp)
    if err: sys.exit("Figure not drawn correctly: " + "; ".join(err) + " (is KaTeX installed?)")
    print("wrote", out)


N,N2,P,P2,P3,G,INK='#7E1F2B','#A8505A','#D3A3A6','#EBD3D2','#FAF3F1','#6B6460','#26201E'
S1,S2,S3='#8A827C','#C9C2BB','#EDE9E4'
W,H=716,344
f=Fig(W,H,INK)
def panel(x,y,w,h,t,c=INK): 
    f.rect(x,y,w,h,'none','#9A928B',.9,7,'4 2.6')
    if t: f.T(x+w/2,y+13,t,8.8,c,cls='b i')
def gauss(x,m,s): return math.exp(-.5*((x-m)/s)**2)
def cur(m,s,h,a,b,y): return [(a+(b-a)*i/80,y-h*gauss(a+(b-a)*i/80,m,s)) for i in range(81)]
pal=dict(frontal=[S2,'#B5ADA6','#D8D2CC'],temporal=[N,N2,'#913541'],parietal=[S3,'#DDD7D1','#CFC8C1'],occipital=[S1,'#9C948D'],cingulate=['#A39B94','#B9B1AA'],insula=[N2])
# top strip
panel(3,3,710,90,'')
f.T(14,15,'Frozen Source Model',8.8,INK,a='l',cls='b i')
for k,i in enumerate(('a','b','c')): f.image(F+f'mind_sagittal_{i}.png',12+k*12,28+k*2.6,50)
f.T(126,40,'T1-weighted',7.2); f.T(126,51,'brain MRI',7.2); f.T(125,64,'MiND data',7,G,cls='i')
f.arrow([(160,52),(175,52)],INK)
g,h1=cortex(181,30,58,'lateral',pal); f.raw(g); g,h2=cortex(243,31,58,'medial',pal); f.raw(g)
f.T(241,82,'150 FreeSurfer measures',7.2)
f.arrow([(306,52),(321,52)],INK)
c=cur(361,13,34,326,396,68); f.line([(326,68)]+c+[(396,68)],'none',0,fill=S3); f.line(c,S1,1); f.line([(326,68),(396,68)],INK,.8); f.line([(378,68),(378,54)],N,1); f.circ(378,53,2.6,N)
f.T(361,82,'normative W-scores',7.2); f.T(361,22,'source data only',7,G,cls='i')
f.arrow([(401,52),(416,52)],INK)
f.rect(420,12,142,71,P3,P,.9,4); f.T(491,23,'Classifier, trained once',7.4,N,cls='b')
for x,y,w,s in((426,33,28,'LR'),(458,33,28,'RF'),(490,33,65,'XGBoost'),(441,55,46,'TabM'),(491,55,50,'TabICL')): f.rect(x,y,w,16,'#fff',P,.7,3); f.T(x+w/2,y+8,s,7)
f.arrow([(563,48),(578,48)],INK)
f.T(643,24,'frozen score',7,G,cls='i'); f.T(643,38,'$\\lambda_i=\\mathrm{logit}\\,\\hat p_i$',8.2); f.T(643,58,'frozen threshold',7,G,cls='i'); f.T(643,72,'$\\tau_s=\\pi_s$',8.2)
# middle
Y=99; hh=154
panel(3,Y,184,hh,'Distribution Shift'); panel(529,Y,184,hh,'Estimation Uncertainty')
f.rect(209,Y,298,hh,P3,N,1.3,7); f.T(358,Y+13,'SAAC: Adaptation Weight',8.8,N,cls='b i')
f.T(95,Y+26,'all target scores, no labels',7,G,cls='i')
a,b,y=14,176,Y+97; c1,c2=cur(62,17,48,a,b,y),cur(124,20,41,a,b,y)
f.line([(a,y)]+c1+[(b,y)],'none',0,fill=S2,op=.75); f.line([(a,y)]+c2+[(b,y)],'none',0,fill=N2,op=.45); f.line(c1,S1,1.1); f.line(c2,N,1.4); f.line([(a,y),(b,y)],INK,.8)
f.T(30,y-37,'source',7,G); f.T(160,y-36,'target',7,N,cls='sb')
for m in(62,124): f.line([(m,y),(m,y+13)],INK,.7,'2 1.6')
f.line([(66,y+10),(120,y+10)],N,1.1); f.head((70,y+10),(121,y+10),N,.8,4.4); f.head((110,y+10),(65,y+10),N,.8,4.4)
f.T(95,y+25,'$\\kappa_U=\\overline{\\lambda}_{\\rm target}-\\overline{\\lambda}_{\\rm source}$',8); f.T(95,y+43,'Is there a reason to adapt?',7.2,N,cls='i')
f.T(621,Y+26,'10 or 25 labeled patients',7,G,cls='i')
a,b,m=540,702,621; c1,c2=cur(m,29,27,a,b,y),cur(m,13,50,a,b,y)
f.line([(a,y)]+c1+[(b,y)],'none',0,fill=S2,op=.75); f.line([(a,y)]+c2+[(b,y)],'none',0,fill=N2,op=.45); f.line(c1,S1,1.1,'3.5 2'); f.line(c2,N,1.4); f.line([(a,y),(b,y)],INK,.8)
f.T(562,y-27,'$k$ = 10',7.2,G); f.T(655,y-43,'$k$ = 25',7.2,N)
f.line([(m,y),(m,y+4)],INK,.8)
f.T(m,y+11,'$\\hat a$',8); f.T(m,y+26,'intercept $\\hat a$, error $\\widehat{\\mathrm{SE}}$',7.4); f.T(m,y+43,'Can the update be trusted?',7.2,N,cls='i')
f.arrow([(188,Y+77),(208,Y+77)],N,1.8); f.arrow([(528,Y+77),(508,Y+77)],N,1.8)
# weight curves
x0,x1,yb,yt=247,392,Y+124,Y+34
def Xk(k): return x0+(x1-x0)*k/4
def Yw(w): return yb-(yb-yt)*w
C={se:[(Xk(4*i/100),Yw((4*i/100)**2/((4*i/100)**2+se*se))) for i in range(101)] for se in(.5,1,2)}
f.line(C[.5]+C[2][::-1],'none',0,fill=P2,op=.75)
for v in(.5,1): f.line([(x0,Yw(v)),(x1,Yw(v))],S2,.6,'2 2')
f.line(C[.5],N,1.8); f.line(C[1],N2,1.6,'5 2.4'); f.line(C[2],S1,1.6,'1.6 1.8')
f.line([(x0,yt-3),(x0,yb),(x1,yb)],INK,.9)
for v in(0,1,2,3,4): f.line([(Xk(v),yb),(Xk(v),yb+3)],INK,.8); f.T(Xk(v),yb+9,str(v),7)
for v in(0,.5,1): f.line([(x0,Yw(v)),(x0-3,Yw(v))],INK,.8); f.T(x0-5,Yw(v),str(v),7,a='r')
f.T(320,yb+21,'shift $|\\kappa_U|$ (logits)',7.4); f.T(222,(yb+yt)/2+4,'weight $w$',7.4,st='ROT')
f.T(396,Yw(1.04),'$\\widehat{\\mathrm{SE}}$ = 0.5',7.2,N,a='l'); f.T(396,Yw(.91),'1',7.2,N2,a='l'); f.T(396,Yw(.78),'2',7.2,G,a='l')
f.T(453,Y+83,'$w=\\dfrac{\\kappa_U^2}{\\kappa_U^2+\\widehat{\\mathrm{SE}}^2}$',8.4)
f.T(450,Y+115,'more shift: larger $w$',7,G,cls='i'); f.T(450,Y+127,'more error: smaller $w$',7,G,cls='i')
f.arrow([(358,Y+hh+1),(358,Y+hh+14)],N,1.8)
# bottom
Z=269; panel(3,Z,710,72,'')
f.T(14,Z+12,'One Joint Update',8.8,INK,a='l',cls='b i'); f.T(14,Z+27,'the same $w$ moves',7,G,a='l',cls='i'); f.T(14,Z+38,'both quantities; the',7,G,a='l',cls='i'); f.T(14,Z+49,'model stays frozen',7,G,a='l',cls='i')
ws=.62
def rail(a,b,t,l,r,eq):
    yy=Z+31; f.T((a+b)/2,Z+11,t,7.6,N,cls='b'); m=a+(b-a)*ws
    f.line([(a,yy),(b,yy)],S3,5); f.line([(a,yy),(m,yy)],N2,5); f.circ(a,yy,4,'#fff',N,1.2); f.circ(b,yy,4,'#fff',N,1.2); f.circ(m,yy,5.2,N,'#fff',1.1)
    f.T(a,yy+14,l,7.4); f.T(b,yy+14,r,7.4); f.T(m,yy+14,'SAAC',7,N,cls='sb'); f.T((a+b)/2,yy+31,eq,7.8)
rail(142,274,'Probability','frozen','full','$\\lambda_i\'=\\lambda_i+w\\,\\hat a$')
rail(328,472,'Decision threshold','$\\mathrm{logit}\\,\\pi_s$','$\\mathrm{logit}\\,\\hat\\pi_t$','$\\mathrm{logit}\\,\\tau\'=(1-w)\\,\\mathrm{logit}\\,\\pi_s+w\\,\\mathrm{logit}\\,\\hat\\pi_t$')
f.line([(514,Z+8),(514,Z+64)],S2,.8)
yy=Z+31; f.T(613,Z+11,'Harm check on the test half',7.6,N,cls='b')
f.rect(526,yy-9,54,18,N,r=0); f.rect(580,yy-9,34,18,P2,r=0); f.rect(614,yy-9,88,18,S3,r=0)
f.line([(580,yy-12),(580,yy+11)],INK,.9,'2.4 1.6'); f.line([(614,yy-12),(614,yy+11)],INK,.9)
f.T(553,yy,'harmful',7,'#fff',cls='sb'); f.T(580,yy+18,'$-0.02$',7.4); f.T(614,yy+18,'0',7.4); f.T(613,yy+31,'change in balanced accuracy',7.2)
render(f, sys.argv[1] if len(sys.argv) > 1 else 'fig1_saac_mechanism.pdf')
