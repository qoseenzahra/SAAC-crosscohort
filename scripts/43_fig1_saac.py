"""Fig. 1: the frozen source model, the SAAC adaptation weight and the joint update, drawn at printed size (7.16 in).

Schematic: the map of the weight is Eq. (4), w = kappa_U^2 / (kappa_U^2 + SE^2), computed exactly; all curves are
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


N,N2,P,P2,P3,G,INK='#16324F','#2F5D8A','#8FB0CC','#C9DAE8','#EDF3F8','#6A6F75','#1D232A'
W,H=716,342
f=Fig(W,H,INK)
def panel(x,w,t,c=N):
    f.rect(x,3,w,H-6,'none','#8C949C',.9,7,'4 2.6'); f.T(x+w/2,17,t,9,c,cls='b i')
panel(3,170,'Frozen Source Model'); panel(180,360,'SAAC: How Far Should the Model Move?'); panel(547,166,'One Joint Update')
# --- left
for k,(dx,i) in enumerate(((0,'a'),(8,'b'),(16,'c'))): h=f.image(F+f'mind_sagittal_{i}.png',13+dx,33+dx*.75,62)
f.T(53,107,'T1-weighted MRI',7.2,INK); f.T(53,118,'MiND data set',7,G,cls='i')
pal=dict(frontal=[P,'#7DA2C2','#A3BFD6'],temporal=[N,'#21456B','#2A527C'],parietal=[P2,'#B9CFE1','#D7E4EF'],occipital=[N2,'#3C6C9A'],cingulate=['#6C93B6','#5C86AC'],insula=[N2])
f.arrow([(95,62),(107,62)],N)
g,h1=cortex(112,29,52,'lateral',pal); f.raw(g); g,h2=cortex(112,31+h1,52,'medial',pal); f.raw(g)
f.T(139,107,'150 brain',7.2); f.T(138,118,'measures',7.2)
f.arrow([(88,126),(88,139)],N)
f.rect(12,141,152,62,P3,P,.9,4); f.T(88,152,'Classifier, trained once',7.6,N,cls='b')
xs=[(12,'LR'),(12,'RF')]
for x,w,s in((17,24,'LR'),(44,24,'RF'),(71,50,'XGBoost'),(124,36,'TabM')): f.rect(x,163,w,14,'#fff',P,.7,3); f.T(x+w/2,170,s,7)
f.rect(60,182,56,14,'#fff',P,.7,3); f.T(88,189,'TabICL',7)
f.arrow([(88,203),(88,216)],N)
f.T(88,225,'score $\\lambda_i=\\mathrm{logit}\\,\\hat p_i$, threshold $\\pi_s$',7.1)
f.line([(12,238),(164,238)],P2,.8)
f.T(88,249,'New target cohort',7.6,N,cls='b')
f.rect(12,259,152,20,P3,N,.9,3); f.raw(f'<path d="M15,259 H88 V279 H15 a3,3 0 0 1 -3,-3 V262 a3,3 0 0 1 3,-3" fill="{P2}" stroke="{N}" stroke-width=".9"/>')
f.T(50,269,'pool',7.2); f.T(126,269,'test half',7.2)
for i in range(10): f.circ(17+i*7.4,292,2.5,N,N,.8)
f.T(95,292,'$k$ = 10 or 25',7.2,a='l'); f.T(88,309,'labeled patients from the pool;',7,G,cls='i'); f.T(88,321,'all other scores are unlabeled',7,G,cls='i')
# --- center top-left: shift
def gauss(x,m,s): return math.exp(-.5*((x-m)/s)**2)
f.T(272,37,'Distribution shift',8.2,N,cls='b'); f.T(272,49,'no labels needed',7,G,cls='i')
X0,X1,YB=192,352,110
def cur(m,s,h,x0=X0,x1=X1,y=YB): return [(x0+(x1-x0)*i/80, y-h*gauss(x0+(x1-x0)*i/80,m,s)) for i in range(81)]
c1,c2=cur(243,17,42),cur(302,20,36)
f.line([(X0,YB)]+c1+[(X1,YB)],'none',0,fill=P2,op=.9); f.line([(X0,YB)]+c2+[(X1,YB)],'none',0,fill=N2,op=.35)
f.line(c1,N2,1.1); f.line(c2,N,1.4); f.line([(X0,YB),(X1,YB)],INK,.8)
f.T(207,84,'source',7,N2); f.T(337,80,'target',7,N,cls='sb')
for m in(243,302): f.line([(m,YB),(m,123)],N,.7,'2 1.6')
f.line([(246,120),(299,120)],N,1.1); f.head((250,120),(299.5,120),N,.8,4.4); f.head((290,120),(245.5,120),N,.8,4.4)
f.T(272,133,'$\\kappa_U=\\overline{\\lambda}_{\\rm target}-\\overline{\\lambda}_{\\rm source}$',8)
f.line([(192,148),(352,148)],P2,.8)
# center bottom-left: uncertainty
f.T(272,161,'Estimation uncertainty',8.2,N,cls='b'); f.T(272,173,'from the few labels',7,G,cls='i')
YB=238
w1,w2=cur(272,27,30,y=YB),cur(272,12,54,y=YB)
f.line([(X0,YB)]+w1+[(X1,YB)],'none',0,fill=P2,op=.9); f.line([(X0,YB)]+w2+[(X1,YB)],'none',0,fill=N2,op=.35)
f.line(w1,N2,1.1,'3.5 2'); f.line(w2,N,1.4); f.line([(X0,YB),(X1,YB)],INK,.8)
f.T(216,216,'$k$ = 10',7.2,N2); f.T(314,190,'$k$ = 25',7.2,N)
f.line([(272,YB),(272,246)],N,.8); f.T(266,252,'$\\hat a$',8)
f.line([(272,243),(299,243)],N2,1.2); f.line([(299,240),(299,246)],N2,1); f.T(312,246,'$\\widehat{\\mathrm{SE}}$',7.2)
f.T(272,268,'intercept $\\hat a$ with error $\\widehat{\\mathrm{SE}}$',7.4)
# center right: heat map of w (exact Eq. 4)
MX,MY,MW,MH=405,73,124,146; n=32
def mix(t):
    a,b=(247,250,252),(22,50,79); m=(143,176,204); u,v,q=(a,m,t*2) if t<.5 else (m,b,t*2-1); return '#%02x%02x%02x'%tuple(round(u[i]+(v[i]-u[i])*q) for i in range(3))
im=Image.new('RGB',(300,300))
for i in range(300):
    for j in range(300):
        k=3*(i+.5)/300; se=2*(299.5-j)/300; w=k*k/(k*k+se*se); c=mix(w); im.putpixel((i,j),tuple(int(c[q:q+2],16) for q in(1,3,5)))
bio=io.BytesIO(); im.save(bio,'PNG'); f.raw(f'<image href="data:image/png;base64,{base64.b64encode(bio.getvalue()).decode()}" x="{MX}" y="{MY}" width="{MW}" height="{MH}" preserveAspectRatio="none"/>')
for wv in(.2,.5,.8):
    q=math.sqrt(wv/(1-wv)); se=min(2,3/q); f.line([(MX,MY+MH),(MX+MW*q*se/3,MY+MH-MH*se/2)],'#fff' if wv>.3 else N,1,'3 2')
f.rect(MX,MY,MW,MH,'none',N,.9,0)
f.T(467,37,'Adaptation weight $w$',8.2,N,cls='b'); f.T(467,53,'$w=\\kappa_U^2\\,/\\,(\\kappa_U^2+\\widehat{\\mathrm{SE}}^2)$',8)
f.T(MX+17,MY+15,'keep<br>frozen',7,N,cls='sb'); f.T(MX+82,MY+108,'full update',7.2,'#fff',cls='sb')
for wv,bg,tc in((.2,'#c9d9e6',N),(.5,'#8fb0cc',N),(.8,'#5c7d9d','#fff')):
    q=math.sqrt(wv/(1-wv)); se=1.12; f.T(MX+MW*q*se/3,MY+MH-MH*se/2,str(wv),7,tc,st=f'background:{bg};padding:0 1pt;line-height:1.05;border-radius:2pt')
for v in(0,1,2,3): f.line([(MX+MW*v/3,MY+MH),(MX+MW*v/3,MY+MH+3)],N,.8); f.T(MX+MW*v/3,MY+MH+9,str(v),7)
for v in(1,2): f.line([(MX,MY+MH-MH*v/2),(MX-3,MY+MH-MH*v/2)],N,.8); f.T(MX-8,MY+MH-MH*v/2,str(v),7)
f.T(467,MY+MH+21,'shift $|\\kappa_U|$ (logits)',7.4); f.T(386,MY+MH/4,'error $\\widehat{\\mathrm{SE}}$',7.4,st='ROT')
f.arrow([(354,95),(374,95)],N,1.5); f.arrow([(354,216),(362,216),(362,196),(374,196)],N,1.5)
# reading strip
f.rect(192,282,336,48,P3,P,.8,4)
for i in range(56): f.raw(f'<rect x="{262+i*3.5:.1f}" y="293" width="3.65" height="8" fill="{mix((i+.5)/56)}"/>')
f.rect(262,293,196,8,'none',N,.7,0)
f.T(256,297,'$w=0$',7.4,a='r'); f.T(464,297,'$w=1$',7.4,a='l')
f.T(202,317,'small shift or uncertain estimate',7,a='l'); f.T(518,317,'large shift, precise estimate',7,a='r')
# --- right
f.T(630,35,'the same $w$ moves both',7.4,G,cls='i')
ws=.62
def rail(y,ttl,l,r,eq):
    f.T(630,y,ttl,7.8,N,cls='b'); a,b=574,686; yy=y+27
    f.line([(a,yy),(b,yy)],P2,5); m=a+(b-a)*ws; f.line([(a,yy),(m,yy)],N2,5)
    f.circ(a,yy,4,'#fff',N,1.2); f.circ(b,yy,4,'#fff',N,1.2); f.circ(m,yy,5.2,N,'#fff',1.1)
    f.T(a,yy+14,l,7.4); f.T(b,yy+14,r,7.4); f.T(m,yy-12,'SAAC',7,N,cls='sb'); f.T(630,yy+29,eq,7.8)
rail(52,'Probability shift','0','$\\hat a$','$\\lambda_i\'=\\lambda_i+w\\,\\hat a$')
rail(126,'Decision threshold','$\\mathrm{logit}\\,\\pi_s$','$\\mathrm{logit}\\,\\hat\\pi_t$','$\\mathrm{logit}\\,\\tau\'=(1-w)\\,\\mathrm{logit}\\,\\pi_s$')
f.T(630,196,'$+\\,w\\,\\mathrm{logit}\\,\\hat\\pi_t$',7.8)
f.line([(557,211),(703,211)],P2,.8)
f.T(630,224,'Was the update harmful?',7.8,N,cls='b'); f.T(630,236,'checked on the test half',7,G,cls='i')
y=268; z=648; b=612
f.rect(560,y-12,b-560,24,N,'none',0,0); f.rect(b,y-12,z-b,24,P2,'none',0,0); f.rect(z,y-12,700-z,24,P3,'none',0,0)
f.line([(z,y-16),(z,y+14)],INK,.9); f.line([(b,y-16),(b,y+14)],INK,.9,'2.4 1.6')
f.T(586,y,'harmful',7,'#fff',cls='sb'); f.T(b,y+21,'$-0.02$',7.4); f.T(z,y+21,'0',7.4)
f.T(630,y+37,'change in balanced accuracy',7); f.T(630,y+48,'against the frozen model',7)
render(f, sys.argv[1] if len(sys.argv) > 1 else 'fig1_saac_mechanism.pdf')
