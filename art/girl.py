"""Models and renders the game's character in Blender (bpy).
usage: python girl.py OUT.png [full|face] [height_px] [samples] [--hair=curls|two|side|beads|crown]
  --layer=body|face|hair|shoe|flair|extra|close renders one transparent game layer
  --dress=0..7|pj|sw0|sw1|ng0..ng4 (nightgowns)|ng5 (bathrobe) --expr=smile|sleep|chew|teeth|pout --pose=rest|a|c --shoe=0..7 --flair=0..5 --extra=0..3 --fit=curls|slick"""
import bpy, sys, math, numpy as np
from mathutils import Vector
from skimage.measure import marching_cubes
from PIL import Image, ImageDraw
OUT=sys.argv[1]; VIEW=sys.argv[2] if len(sys.argv)>2 else 'full'
PX=int(sys.argv[3]) if len(sys.argv)>3 else 700; SPP=int(sys.argv[4]) if len(sys.argv)>4 else 32
opt=lambda k,d:next((a.split('=')[1] for a in sys.argv if a.startswith('--'+k+'=')),d)
HAIR=opt('hair','curls'); LAYER=opt('layer','all'); DRESS=opt('dress','0'); EXPR=opt('expr','smile'); SHOE=int(opt('shoe','0')); FLAIR=int(opt('flair','0')); EXTRA=int(opt('extra','0')); FIT=opt('fit','slick' if HAIR in('two','side','beads') else 'curls')
WANT=lambda *l:LAYER=='all' or LAYER in l
rng=np.random.default_rng(4)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene; col=sc.collection

# ---------- distance-field sculpting ----------
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def smax(a,b,k): return -smin(-a,-b,k)
def ell(p,c,r):
    q=p-np.array(c); r=np.array(r); a=np.linalg.norm(q/r,axis=-1); b=np.linalg.norm(q/(r*r),axis=-1)
    return a*(a-1)/np.maximum(b,1e-6)
def sph(p,c,r): return np.linalg.norm(p-np.array(c),axis=-1)-r
def cap(p,a,b,ra,rb):
    a,b=np.array(a,float),np.array(b,float); d=b-a
    t=np.clip(((p-a)@d)/(d@d),0,1); return np.linalg.norm(p-a-t[...,None]*d,axis=-1)-(ra+(rb-ra)*t)
def mir(p): q=p.copy(); q[...,0]=np.abs(q[...,0]); return q
def mesh(name,f,lo,hi,h,mat,colour=None):
    ax=[np.arange(l,u+h,h) for l,u in zip(lo,hi)]
    v=np.empty([len(a) for a in ax],np.float32); Y,Z=np.meshgrid(ax[1],ax[2],indexing='ij')
    for i,x in enumerate(ax[0]): v[i]=f(np.stack([np.full_like(Y,x),Y,Z],-1))
    V,F,_,_=marching_cubes(v,0,spacing=(h,)*3); V=V+np.array([a[0] for a in ax])
    return poly(name,V,F[:,::-1],mat,colour(V) if colour else None)
def poly(name,V,F,mat,c=None,uv=None):
    m=bpy.data.meshes.new(name); m.from_pydata(V.tolist(),[],F.tolist() if hasattr(F,'tolist') else F); m.update()
    m.shade_smooth()
    if c is not None:
        a=m.color_attributes.new('Col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',np.c_[c,np.ones(len(c))].astype(np.float32).ravel())
    if uv is not None:
        l=m.uv_layers.new(name='UV'); l.data.foreach_set('uv',np.asarray(uv,np.float32).ravel())
    o=bpy.data.objects.new(name,m); col.objects.link(o); m.materials.append(mat); m.validate(); return o
def lin(h): c=np.array([int(h[i:i+2],16)/255 for i in (1,3,5)]); return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
def mat(name,c=None,rough=.5,vcol=False,img=None,**kw):
    m=bpy.data.materials.new(name); m.use_nodes=True; n=m.node_tree; b=n.nodes['Principled BSDF']
    b.inputs['Roughness'].default_value=rough
    if c: b.inputs['Base Color'].default_value=(*lin(c),1)
    for k,v in kw.items(): b.inputs[k.replace('_',' ')].default_value=v
    if vcol: a=n.nodes.new('ShaderNodeVertexColor'); a.layer_name='Col'; n.links.new(a.outputs[0],b.inputs['Base Color'])
    if img: t=n.nodes.new('ShaderNodeTexImage'); t.image=img; n.links.new(t.outputs[0],b.inputs['Base Color'])
    return m
SKIN=lin('#c98d63')
skin=mat('skin',rough=.48,vcol=True,Subsurface_Weight=.22,Subsurface_Radius=(1,.35,.2),Subsurface_Scale=.09,Specular_IOR_Level=.38)

# ---------- head ----------
H=np.array([0,-.04,5.6]); EX,EZ=.375,-.07; EC=np.array([EX,-.475,EZ]); ER=.35
EW,EU,ED=.27,.228,.195  # eye opening: half width, up, down
MZ,MW,MD=(-.47,.27,.215) if EXPR=='teeth' else (-.515,.19,.115); OPEN=EXPR in('smile','teeth')
up=lambda x:MZ+(.35 if EXPR=='teeth' else 1.5)*x*x
lowr=lambda x:MZ-MD*np.clip(1-(x/MW)**2,0,1)**(.6 if EXPR=='teeth' else 1)+(.35 if EXPR=='teeth' else 1.5)*x*x
def base(p):
    q=mir(p)
    d=ell(p,(0,.12,.2),(.93,.97,.92)); d=smin(d,ell(p,(0,-.14,-.34),(.6,.66,.52)),.3)
    d=smin(d,sph(q,(.36,-.46,-.33),.27),.26); d=smin(d,sph(p,(0,-.56,-.74),.115),.24)
    d=smin(d,ell(p,(0,-.865,-.285),(.07,.075,.055)),.07)
    return d
def front(x,z,f=base):
    x,z=np.broadcast_arrays(np.asarray(x,float),np.asarray(z,float)); a=np.full(x.shape,-1.5); b=np.full(x.shape,-.2)
    for _ in range(26):
        m=(a+b)/2; o=f(np.stack([x,m,z],-1))>0; a=np.where(o,m,a); b=np.where(o,b,m)
    return a
xs=np.linspace(-MW,MW,15); lipU=np.stack([xs,front(xs,up(xs)),up(xs)],-1); lipL=np.stack([xs,front(xs,lowr(xs)),lowr(xs)],-1)
def tube(p,L,r):
    d=np.full(p.shape[:-1],9.)
    for i in range(len(L)-1): d=np.minimum(d,cap(p,L[i],L[i+1],r[i],r[i+1]))
    return d
taper=np.sqrt(np.clip(1-(xs/(MW*1.06))**2,0,1))
def lid(p):  # signed almond opening of the eye
    q=mir(p); x=(q[...,0]-EX)/EW; z=q[...,2]-EZ-.02*x
    hi=EU*np.clip(1-np.abs(x)**2.3,0,1); lo=-ED*np.clip(1-np.abs(x)**2.2,0,1)
    return np.maximum(np.maximum(z-hi,lo-z),(np.abs(x)-1)*.2)
def head(p):
    q=mir(p); d=base(p)
    d=smin(d,sph(q,EC,ER+.034),.045)
    if EXPR!='sleep': d=smax(d,-np.maximum(lid(p),p[...,1]+.42),.02)
    near=(p[...,1]<-.4)&(p[...,2]<-.1)
    if near.any() and OPEN:
        s=p[near]; e=d[near]
        e=smin(e,tube(s,lipU+[0,.012,.008],.012*taper+.004),.035); e=smin(e,tube(s,lipL+[0,.01,-.012],.018*taper+.004),.035)
        x,z=s[:,0],s[:,2]; c=np.maximum(np.maximum(z-up(x),lowr(x)-z),(np.abs(x)-MW)); c=np.maximum(c,s[:,1]+.45)
        d[near]=smax(e,-c,.014) if OPEN else e
    ear=smax(ell(q,(.95,.08,-.1),(.085,.17,.24)),-ell(q,(1.03,.02,-.08),(.06,.09,.15)),.04)
    return smin(d,ear,.05)
def headcol(V):
    q=mir(V); c=np.tile(SKIN,(len(V),1))
    def tint(w,h): nonlocal c; w=np.clip(w,0,1)[:,None]; c=c*(1-w)+lin(h)*w
    tint(.6*np.exp(-((q[:,0]-.52)**2+(q[:,2]+.4)**2)/.02)*(V[:,1]<0),'#d9685c')
    tint(.25*np.exp(-(V[:,0]**2+(V[:,2]+.285)**2)/.008)*(V[:,1]<-.8),'#cf6f5c')
    if not OPEN: return c
    f=(V[:,1]<-.5)
    tint(.8*np.clip(1.7-np.minimum(tube(V,lipU+[0,.012,.008],.012*taper),tube(V,lipL+[0,.01,-.012],.018*taper))/.012,0,1)*f*(np.abs(V[:,0])<MW+.025),'#b8544c')
    x,z=V[:,0],V[:,2]
    tint(((z<up(x)-.004)&(z>lowr(x)+.004)&(V[:,1]>front(x,z)+.05)&(np.abs(x)<MW)&(V[:,1]<-.3))*1.,'#5a1a1e')
    tint(.35*np.exp(-np.maximum(lid(V),0)**2/.0009)*(V[:,1]<-.6)*(q[:,2]>EZ),'#8a5236')
    return c
o=mesh('head',head,(-1.12,-1.2,-1.05),(1.12,1.2,1.2),.0125,skin,headcol); o.location=H
# eyes
def eyes():
    n,m=160,96; A=np.linspace(0,math.pi,n)[:,None]; B=np.linspace(0,2*math.pi,m,endpoint=False)[None]
    P=np.stack([np.sin(A)*np.cos(B),-np.cos(A)*np.ones_like(B),np.sin(A)*np.sin(B)],-1).reshape(-1,3)
    F=[[i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j] for i in range(n-1) for j in range(m)]
    a=np.repeat(A[:,0],m)/.66; b=np.tile(B[0],n); ray=.5+.5*np.sin(b*23+3*np.sin(b*7))
    c=np.tile(lin('#f7f1ee'),(len(P),1)); w=lin('#2f150a')*(1-ray[:,None]*.6)+lin('#7d431f')*ray[:,None]*.6
    k=np.clip((1.02-a)/.05,0,1)[:,None]; c=c*(1-k)+w*k; k=np.exp(-((a-.98)/.07)**2)[:,None]*.8; c=c*(1-k)+lin('#160a06')*k
    k=np.clip((.52-a)/.05,0,1)[:,None]; c=c*(1-k)+.002*k
    e=mat('eye',rough=.25,vcol=True,Coat_Weight=.55,Coat_Roughness=.05)
    for s in (-1,1):
        t=-s*.035; R=np.array([[math.cos(t),-math.sin(t),0],[math.sin(t),math.cos(t),0],[0,0,1]])
        poly('eye',(P*ER)@R.T+EC*[s,1,1]+H,F,e,c)
if EXPR!='sleep': eyes()
spark=mat('spark','#ffffff',.3,Emission_Color=(1,1,1,1),Emission_Strength=1.4)
for sx in (-1,1) if EXPR!='sleep' else ():
    for dx,dz,rr in ((-.085,.10,.052),(.075,-.095,.024)):
        y=-math.sqrt(ER**2-dx*dx-dz*dz)-.002; mesh('spark',lambda q:ell(q,(0,0,0),(rr,rr*.35,rr*1.1)),(-.07,)*3,(.07,)*3,.004,spark).location=H+EC*[sx,1,1]+[dx+sx*-.012,y,dz]
# teeth
tooth=mat('tooth','#f6efe4',.2,Subsurface_Weight=.2,Subsurface_Scale=.03)
def teeth(p):
    d=np.full(p.shape[:-1],9.); 
    x=p[...,0]; y=float(front(0,MZ))+.06+1.2*x*x
    if EXPR!='teeth': return np.maximum(np.maximum(np.abs(p[...,1]-y)-.03,np.abs(p[...,2]-up(x)+.012)-.042),np.abs(x)-.165)
    d=np.full(p.shape[:-1],9.)
    for z0,xx,w,h in ((-.05,(-.19,-.066,.066,.19),.062,.068),(None,(-.142,-.048,.048,.142),.0475,.05)):
        for a in xx:
            zc=float(up(a))+z0 if z0 else float(lowr(a))+.03
            q=np.abs(p-np.array([a,float(front(0,MZ))+.075+1.0*a*a,zc]))-np.array([w,.03,h]); d=np.minimum(d,np.linalg.norm(np.maximum(q+.026,0),axis=-1)+np.minimum(q.max(-1)+.026,0)-.026)
    return d
if OPEN: mesh('teeth',teeth,(-.36,-1.0,-.85),(.36,-.5,-.36),.006,tooth).location=H

# ---------- body ----------
POSE=opt('pose','rest'); RAISE={'rest':(0,0),'a':(104,38),'c':(98,98)}[POSE]   # degrees each arm is lifted (viewer's right, left)
def unpose(p):   # bring a lifted arm back to its resting place, mirrored to one side
    q=mir(p); a=np.radians(np.where(p[...,0]>0,*RAISE)); x,z=q[...,0]-.68,q[...,2]-4.8
    q[...,0]=.68+x*np.cos(a)+z*np.sin(a); q[...,2]=4.8-x*np.sin(a)+z*np.cos(a); return q
def arms(q):
    d=cap(q,(.72,.08,4.82),(1.2,.1,3.98),.155,.13); d=smin(d,cap(q,(1.2,.1,3.98),(1.52,-.12,3.3),.13,.095),.07)
    d=smin(d,ell(q,(1.6,-.16,3.08),(.09,.15,.17)),.07)
    for y,l in ((-.25,.25),(-.175,.3),(-.1,.29),(-.03,.23)): d=smin(d,cap(q,(1.63,y-.02,2.98),(1.65,y-.05,2.98-l),.047,.036),.018)
    d=smin(d,cap(q,(1.56,-.27,3.13),(1.5,-.4,2.9),.05,.04),.03)
    return d
def body(p):
    q=mir(p); d=cap(p,(0,.1,5.7),(0,.08,4.95),.17,.22)
    d=smin(d,ell(p,(0,.08,4.45),(.5,.36,.8)),.25); d=smin(d,cap(q,(.3,.08,4.98),(.66,.08,4.84),.14,.16),.16)
    d=smin(d,arms(unpose(p)),.08)
    d=smin(d,cap(q,(.33,.08,3.2),(.35,.05,1.72),.22,.165),.1); d=smin(d,ell(q,(.35,-.04,1.72),(.145,.14,.17)),.1)
    return smin(d,smin(cap(q,(.35,.05,1.72),(.36,.12,1.1),.145,.155),cap(q,(.36,.12,1.1),(.36,.1,.3),.155,.11),.06),.1)
def bodycol(V):
    q=mir(V); c=np.tile(SKIN,(len(V),1)); w=.35*np.exp(-((q[:,0]-.35)**2+(q[:,2]-1.72)**2)/.03)*(V[:,1]<0)+.25*np.clip((2.75-q[:,2])/.15,0,1)*(q[:,0]>.95)
    return c*(1-w[:,None])+lin('#c8705a')*w[:,None]
mesh('body',body,(-1.85,-.6,.1) if POSE=='rest' else (-2.5,-.6,.1),(1.85,.7,5.8) if POSE=='rest' else (2.5,.7,6.6),.022,skin,bodycol)
# socks, shoes
sock=mat('sock','#fbf7f6',.9,Sheen_Weight=.4)
mesh('sock',lambda p:np.maximum(cap(mir(p),(.36,.12,1.1),(.36,.1,.25),.185,.14)+.006*np.sin(p[...,2]*70),p[...,2]-(.86+.02*np.sin(8*np.arctan2(p[...,1]-.1,mir(p)[...,0]-.36)))),(-.7,-.3,.1),(.7,.5,1),.014,sock)
sole=mat('sole','#5b2233',.6)
def shoes(p):
    q=mir(p); d=smin(ell(q,(.37,-.25,.2),(.24,.36,.2)),ell(q,(.36,.12,.24),(.19,.24,.22)),.12)
    d=np.maximum(d,.07-p[...,2]); d=smax(d,-ell(q,(.365,.0,.5),(.165,.29,.22)),.03)
    return np.minimum(d,np.maximum(np.abs(ell(q,(.365,.05,.36),(.2,.2,.3)))-.02,np.abs(p[...,2]-.42+.25*(p[...,1]))-.045))
def solef(p): return np.maximum(np.maximum(np.minimum(ell(mir(p),(.37,-.25,.1),(.26,.38,.3)),ell(mir(p),(.36,.12,.1),(.21,.26,.3))),p[...,2]-.085),.0-p[...,2])
def closed(p,top): q=mir(p); d=smin(ell(q,(.37,-.25,.2),(.25,.37,.23)),ell(q,(.36,.12,.24),(.2,.25,.25)),.12); d=smin(d,cap(q,(.36,.12,.3),(.36,.12,top),.19,.215),.1); return np.maximum(np.maximum(d,.05-p[...,2]),p[...,2]-top)
def feet(name,f,mt,h=.012,top=.7): mesh(name,f,(-.75,-.75,.0),(.75,.55,top),h,mt)
def heart3(p,c,r): q=(p-np.array(c))/r*1.15; x,y,z=q[...,0],q[...,1]*1.6,q[...,2]; return ((x*x+2.25*y*y+z*z-1)**3-x*x*z**3-.1125*y*y*z**3)
if WANT('shoe'):
    if SHOE in(5,6,7):
        fur=mat('fur',{5:'#fff6f8',6:'#a97be0',7:'#ff8bad'}[SHOE],.95,Sheen_Weight=1.); pk=mat('pk','#ff9dbb',.6); bk=mat('bk','#3a1a28',.3)
        ears={5:lambda p:np.minimum(ell(mir(p)-[.37,-.3,.55],(-.09,0,0),(.055,.045,.17)),ell(mir(p)-[.37,-.3,.55],(.09,0,0),(.055,.045,.17))),
              6:lambda p:np.minimum(cap(mir(p),(.25,-.33,.38),(.22,-.33,.55),.075,.012),cap(mir(p),(.49,-.33,.38),(.52,-.33,.55),.075,.012)),
              7:lambda p:np.maximum(np.abs(np.hypot(mir(p)[...,0]-.36,p[...,1]-.12)-.215)-.035,np.abs(p[...,2]-.44)-.05)}[SHOE]
        feet('shoe',lambda p:np.minimum(closed(p,.42),ears(p)),fur,top=.8)
        if SHOE==7: feet('shoe',lambda p:heart3(mir(p),(.37,-.5,.38),.13),mat('hs','#e0214f',.3,Coat_Weight=.6),.007)
        if SHOE<7: feet('shoe',lambda p:ell(mir(p),(.37,-.62,.26),(.035,.03,.028)),pk); feet('shoe',lambda p:np.minimum(sph(mir(p),(.28,-.575,.32),.026),sph(mir(p),(.46,-.575,.32),.026)),bk)
    elif SHOE==2:
        feet('shoe',lambda p:closed(p,1.0),mat('boot','#8b5fd0',.3,Coat_Weight=.7),top=1.05); feet('shoe',lambda p:np.maximum(np.abs(np.hypot(mir(p)[...,0]-.36,p[...,1]-.12)-.215)-.03,np.abs(p[...,2]-.98)-.045),mat('cuff','#ffc93c',.5),top=1.1)
        fm=mat('fm','#ffd9e6',.5); feet('shoe',lambda p:np.minimum.reduce([ell(mir(p),(.36+.075*math.cos(k*1.2566+1.57),-.135,.62+.075*math.sin(k*1.2566+1.57)),(.05,.03,.05)) for k in range(5)]),fm,.008,.8); feet('shoe',lambda p:ell(mir(p),(.36,-.16,.62),(.035,.025,.035)),mat('fy','#ffc93c',.4),.008,.8)
        feet('sole',solef,sole,top=.12)
    elif SHOE==1:
        feet('shoe',lambda p:closed(p,.5),mat('snk','#ff7fb8',.6)); feet('sole',lambda p:solef(p-np.array([0,0,.05])),mat('ws','#ffffff',.4),top=.2)
        feet('shoe',lambda p:np.minimum.reduce([ell(mir(p),(.37,-.3-.05*k,.44-.045*k),(.11,.03,.022)) for k in range(4)]),mat('lace','#ffffff',.6),.008)
    else:
        cc={0:'#d81e5b',3:'#ffc02e',4:'#ff8bad'}[SHOE]; feet('shoe',shoes,mat('shoe',cc,.22,Coat_Weight=.8,Coat_Roughness=.05,Metallic=.75 if SHOE==3 else 0)); feet('sole',solef,sole,top=.12)
        if SHOE==4: feet('shoe',lambda p:heart3(mir(p),(.37,-.5,.37),.1),mat('hs','#e0214f',.2,Coat_Weight=1.),.007)
gold=mat('gold','#ffc93c',.25,Metallic=.9)

# ---------- dress ----------
DR=[('#fbd7e3','#e0366f','#fff4f7'),('#ffffff','#e0214f','#ff9dbb'),('#bfe6f7','#7a4fc7','#ffffff'),('#ff9dbb','#2f9e57','#ffffff'),('#fff1ae','#ff7a59','#7fd0ee'),('#e8304a','#2b1a24','#2b1a24'),('#ffd45c','#ffffff','#ffffff'),('#dcc3f5','#8b5fd0','#ffffff'),('#cfb0ea','#8a62ad','#ffffff'),('#4f86c6','#2f5d96','#3f5f8f'),('#e58a3c','#b5601f','#6f8f4f'),
('#a48be8','#5b3fb8','#ffffff'),('#ffafc9','#e0366f','#ffffff'),('#98e6cb','#2fa58a','#ffffff'),('#ffe487','#ff7a59','#ffffff'),('#8fc6f7','#3f78d0','#ffffff'),('#fff1f5','#ff7fa5','#ffc9da')]
SW=DRESS[:2]=='sw'; NG=DRESS[:2]=='ng'; DI=8 if DRESS=='pj' else 9+int(DRESS[2]) if SW else 11+int(DRESS[2]) if NG else int(DRESS); BASE,TRIM,TULLE=DR[DI]
def fabric():
    S=1024; im=Image.new('RGB',(S,S),BASE); d=ImageDraw.Draw(im)
    def poly2(P,c,x,y):
        for ox in (-S,0,S):
            for oy in (-S,0,S): d.polygon([(x+ox+a,y+oy+b) for a,b in P],fill=c)
    def el(x,y,a,b,c,rot=0): poly2([(a*math.cos(t)*math.cos(rot)-b*math.sin(t)*math.sin(rot),a*math.cos(t)*math.sin(rot)+b*math.sin(t)*math.cos(rot)) for t in np.linspace(0,6.283,40)],c,x,y)
    def fl(x,y,r,c,m):
        for k in range(5): a=k*2*math.pi/5+x; el(x+r*.62*math.cos(a),y+r*.62*math.sin(a),r*.5,r*.5,c)
        el(x,y,r*.32,r*.32,m)
    def ht(x,y,r,c): poly2([(r*.0625*16*math.sin(t)**3,-r*.0625*(13*math.cos(t)-5*math.cos(2*t)-2*math.cos(3*t)-math.cos(4*t))) for t in np.linspace(0,6.283,60)],c,x,y)
    def bf(x,y,r,c,e):
        for q in (-1,1): el(x+q*r*.5,y-r*.28,r*.52,r*.38,c,q*-.6); el(x+q*r*.38,y+r*.38,r*.34,r*.3,e,q*.6); el(x+q*r*.55,y-r*.3,r*.16,r*.12,'#ffffff',q*-.6)
        el(x,y,r*.08,r*.6,'#54183f')
    def st(x,y,r,c): poly2([(r*(1 if k%2==0 else .48)*math.sin(k*math.pi/5),-r*(1 if k%2==0 else .48)*math.cos(k*math.pi/5)) for k in range(10)],c,x,y)
    def be(x,y,r,c=None):
        poly2([(r*.85*math.sin(t)*(1 if t<9 else 1)*(1-.28*(1-math.cos(t))/2) ,-r*.95*math.cos(t)) for t in np.linspace(0,6.283,40)],'#d81f3a',x,y); st(x,y-r*.85,r*.6,'#2f9e57')
        for a,b in ((-.35,-.1),(.35,-.1),(0,.25),(-.22,.55),(.22,.55),(0,-.3)): el(x+a*r,y+b*r,r*.06,r*.09,'#ffe08a')
    def bw(x,y,r,c,e): poly2([(0,0),(-r,-r*.55),(-r,r*.55)],c,x,y); poly2([(0,0),(r,-r*.55),(r,r*.55)],c,x,y); el(x,y,r*.22,r*.26,e)
    if SW:
        for k in range(4): d.rectangle([0,k*256,S,k*256+96],fill='#f6efe2'); d.rectangle([0,k*256+150,S,k*256+176],fill=TRIM)
    for i in range(4):
        for j in range(4):
            x,y=(128+i*256+(128 if j%2 else 0))%S,128+j*256; x2,y2,k=(x+128)%S,y+20,(i+j//2)%2
            if DI==0: el(x+48,y+30,34,13,'#5fae72',.5);el(x-48,y+30,34,13,'#5fae72',-.5); fl(x,y,62,['#e2447e','#8b5fd0'][k],'#ffd257'); fl(x2,y2,24,'#ffffff','#ffb52e')
            if DI==1: ht(x,y,62,['#e0214f','#ff8bad'][k]); ht(x2,y2,22,'#ffb8cc')
            if DI==2: bf(x,y,84,['#9a6be0','#ff7fb8'][k],['#ff8bc0','#ffc93c'][k]); el(x2,y2,10,10,'#ffffff')
            if DI==3: be(x,y,62); fl(x2,y2,34,'#ffffff','#ffc93c')
            if DI==4: st(x,y,64,['#ff7a59','#3aaedb','#a97be0','#ff5c8d'][(i+j)%4]); st(x2,y2,22,'#ffffff')
            if DI==5: el(x,y,46,46,'#2b1a24'); el(x2,y2,18,18,'#2b1a24')
            if DI==6: fl(x,y,66,'#ffffff','#ff9b21'); el(x2,y2,9,9,'#ffffff')
            if DI==11:
                if k: el(x,y,62,62,'#ffe27a'); el(x+28,y-14,50,50,BASE)
                else: st(x,y,58,'#ffffff')
                st(x2,y2,20,'#ffd84d')
            if DI==12: ht(x,y,60,['#e0214f','#ffffff'][k]); el(x2,y2,9,9,'#ffffff')
            if DI==13: bf(x,y,84,['#a97be0','#ff7fb8'][k],['#ff8bc0','#ffc93c'][k]); el(x2,y2,9,9,'#ffffff')
            if DI==14: fl(x,y,62,['#ff8bad','#a97be0'][k],'#fff3b0'); fl(x2,y2,22,'#ffffff','#ff9b21')
            if DI==15:
                for a,b,q in ((-34,8,30),(0,-8,40),(36,10,28),(0,16,34)): el(x+a,y+b,q,q*.8,'#ffffff')
                st(x2,y2,20,'#ffd84d')
            if DI in(7,8): bw(x,y,58,'#8b5fd0' if k or DI==8 else '#ffffff','#6a3fb0' if k or DI==8 else '#c9a4ee')
    f=OUT+'.fabric.png'; im.save(f); g=bpy.data.images.load(f); g.pack(); import os; os.remove(f); return g
cloth=mat('cloth',rough=.75,img=fabric(),Sheen_Weight=.35,Subsurface_Weight=.05)
trim=mat('trim',TRIM,.4,Sheen_Weight=.5); white=mat('tulle',TULLE,.8,Sheen_Weight=.3)
def lathe(name,prof,mt,folds,amp,n=720,phase=0,thick=.018,rep=(9,3)):
    """prof: list of (z, rx, ry, foldscale); smooth interpolated"""
    P=np.array(prof,float); t=np.linspace(0,1,90); k=np.linspace(0,1,len(P)); from scipy.interpolate import PchipInterpolator as I
    Z,X,Y,A=[I(k,P[:,i])(t)[:,None] for i in range(4)]; th=np.linspace(0,2*np.pi,n,endpoint=False)[None]
    w=np.sin(folds*th+phase+.9*np.sin(3*th+phase)+.25*t[:,None])+.35*np.sin(folds*1.9*th+2+phase); g=1+A*amp*w
    V=np.stack([X*g*np.cos(th),.08+Y*g*np.sin(th),Z+A*amp*.35*np.sin(folds*th+1)],-1).reshape(-1,3)
    F=[];U=[]; m=len(t)
    for i in range(m-1):
        for j in range(n):
            a=(j+1)%n; F.append([i*n+j,(i+1)*n+j,(i+1)*n+a,i*n+a]); u0,u1=j/n*rep[0],(j+1)/n*rep[0]; v0,v1=-t[i]*rep[1],-t[i+1]*rep[1]; U+=[(u0,v0),(u0,v1),(u1,v1),(u1,v0)]
    o=poly(name,V,F,mt,uv=U); s=o.modifiers.new('s','SOLIDIFY'); s.thickness=thick; return o
DRESSED=DRESS!='pj' and not SW
if NG:
    lathe('bodice',[(5.02,.44,.36,0),(4.9,.64,.44,0),(4.62,.68,.50,.1),(4.44,.70,.52,.2)],cloth,14,.05,rep=(4,.4),thick=.03)
    lathe('skirt',[(4.5,.69,.51,.2),(4.3,.76,.58,.6),(3.6,.93,.77,.9),(2.6,1.13,.98,1),(1.32,1.34,1.2,1.2)],cloth,11,.045,rep=(4,1.7))
    lathe('hem',[(1.42,1.31,1.17,1.2),(1.2,1.38,1.24,1.7),(1.04,1.43,1.29,2)],white,33,.03)
    lathe('sash',[(4.56,.70,.52,.1),(4.48,.715,.535,.1),(4.40,.73,.55,.1)],trim,9,.02,thick=.03)
elif DRESSED:
    lathe('bodice',[(5.02,.44,.36,0),(4.9,.64,.44,0),(4.5,.66,.48,.1),(4.1,.58,.44,.12),(3.86,.54,.42,.1)],cloth,14,.05,rep=(4,1.1),thick=.03)
    lathe('skirt',[(3.9,.54,.42,.2),(3.68,.80,.66,.6),(3.1,1.13,.98,1),(2.4,1.36,1.22,1.2),(2.08,1.44,1.30,1.3)],cloth,13,.05,rep=(6,1.7))
    lathe('hem',[(2.14,1.42,1.28,1.3),(2.02,1.47,1.33,1.6),(1.93,1.51,1.37,1.9)],trim,39,.022)
    lathe('tulle',[(3.2,1.0,.86,1),(2.2,1.36,1.22,1.2),(1.84,1.42,1.28,1.8)],white,31,.035,phase=1)
    lathe('sash',[(4.0,.58,.45,.1),(3.9,.585,.46,.1),(3.78,.62,.49,.1)],trim,9,.03,thick=.03)
def sleeve(p):
    q=unpose(p)-np.array([.8,.08,4.72]); a=.42; u=q[...,0]*math.cos(a)-q[...,2]*math.sin(a); v=q[...,0]*math.sin(a)+q[...,2]*math.cos(a)
    th=np.arctan2(q[...,1],u); r=np.sqrt(u*u+q[...,1]**2); d=np.sqrt((r/(.31+.012*np.sin(15*th)))**2+(v/.33)**2)-1
    return np.maximum(d*.3,-.24-v)
def pjs(p):
    q=mir(p); d=body(p)-.075-.012*np.sin(p[...,2]*11+q[...,0]*6); d=np.maximum(d,np.where(np.abs(p[...,0])<.62,p[...,2]-5.0-.25*np.clip(np.abs(p[...,0])*1.2-.3,-.2,.1),-9))
    u=unpose(p); d=np.maximum(d,.5-p[...,2]); d=np.maximum(d,np.where((u[...,0]>.95)&(np.abs(p[...,0])>.9),3.42-u[...,2],-9))
    hw=np.clip((5.0-p[...,2])/1.8,0,1); top=smax((np.sqrt((p[...,0]/(.50+.24*hw+.012*np.sin(9*np.arctan2(p[...,1],p[...,0]))*hw))**2+((p[...,1]-.08)/(.37+.17*hw))**2)-1)*.4,np.abs(p[...,2]-3.98)-.86,.06); return np.minimum(d,top)
def sweater(p):
    q=mir(p); u=unpose(p); rib=.011*np.sin(p[...,0]*46)+.008*np.sin(p[...,2]*30)
    a=np.maximum(arms(u)-.11-rib,3.42-u[...,2]); a=np.maximum(a,-(q[...,0]-.5)); hw=np.clip((5.0-p[...,2])/1.6,0,1); th=np.arctan2(p[...,1],p[...,0])
    t=smax((np.sqrt((p[...,0]/(.60+.16*hw))**2+((p[...,1]-.08)/(.46+.12*hw))**2)-1)*.42-rib*.7,np.abs(p[...,2]-4.1)-.88,.09)
    n=np.maximum(np.abs(np.hypot(p[...,0],p[...,1]-.09)-.30)-.07-.008*np.sin(24*th),np.abs(p[...,2]-5.02)-.13); return np.minimum(smin(t,a,.09),n)
def pants(p): d=body(p)-.085-.014*np.sin(p[...,2]*8+mir(p)[...,0]*7); return np.maximum(np.maximum(d,p[...,2]-3.5),np.maximum(.42-p[...,2],np.abs(p[...,0])-.85))
if SW:
    mesh('pj',pants,(-.9,-.65,.38),(.9,.75,3.55),.018,mat('denim',TULLE,.85,Sheen_Weight=.3))
    mesh('pj',lambda p:np.minimum(np.abs(np.abs(p[...,2]-.5)-.0)-.07,9)*0+np.maximum(np.maximum(body(p)-.115,np.abs(p[...,2]-.52)-.07),np.abs(p[...,0])-.85),(-.9,-.65,.38),(.9,.75,.65),.018,mat('cuffs','#dfe6ee' if DRESS=='sw0' else '#5c7a40',.9))
s=mesh('sleeve',sleeve,(-1.35,-.4,4.2),(1.35,.55,5.45),.014,cloth) if DRESSED else mesh('pj',sweater if SW else pjs,(-2.5,-.65,.4),(2.5,.75,6.6),.02,cloth)
V=np.array([v.co for v in s.data.vertices]); l=s.data.uv_layers.new(name='UV'); ix=np.array([k.vertex_index for k in s.data.loops]); l.data.foreach_set('uv',(np.c_[V[ix,0]*1.1+V[ix,1]*.8,V[ix,2]*1.1]).astype(np.float32).ravel())
def bow(c,s,rot=0):
    def f(p):
        q=(p-np.array(c))/s; r=mir(q); d=smax(ell(r,(.5,0,.05),(.44,.13,.29)),-ell(r,(.6,-.12,.05),(.25,.12,.13)),.05); 
        return np.minimum(np.minimum(d,ell(q,(0,-.05,0),(.12,.15,.15))),np.maximum(np.abs(q[...,1]-.03+.05*np.sin(r[...,0]*9))-.025,np.maximum(np.abs(r[...,0]+.45*q[...,2]-.04)-.11,np.maximum(q[...,2],-.75-q[...,2]))))*s
    return f
if NG: mesh('bow',bow((0,-.60,4.47),.42),(-.5,-.85,4.1),(.5,-.45,4.75),.009,trim)
elif DRESSED: mesh('bow',bow((0,-.54,3.9),.66),(-.75,-.85,3.3),(.75,-.4,4.25),.011,trim)
def ringt(name,c,rx,ry,z,r,mt,wave=0,n=200):
    cu=bpy.data.curves.new(name,'CURVE'); cu.dimensions='3D'; cu.bevel_depth=r; sp=cu.splines.new('POLY'); sp.points.add(n-1); sp.use_cyclic_u=True
    for i in range(n): a=i/n*2*math.pi; sp.points[i].co=(rx*math.cos(a),c+ry*math.sin(a),z+wave*math.sin(a)+.0,1)
    ob=bpy.data.objects.new(name,cu); cu.materials.append(mt); col.objects.link(ob)
if not SW: ringt('collar',.08,.44,.36,5.02,.034,trim)

for o in col.objects:
    if o.name.split('.')[0] in ('body','sock','shoe','sole','bodice','skirt','hem','tulle','sash','sleeve','bow','collar','pj'): o.scale=(.88,.88,.9)
# ---------- hair ----------
def strands(name,groups,rad,mt):
    cu=bpy.data.hair_curves.new(name); cu.add_curves([len(g) for g in groups]); P=np.concatenate(groups).astype(np.float32)
    cu.attributes['position'].data.foreach_set('vector',P.ravel()); a=cu.attributes.new('radius','FLOAT','POINT'); a.data.foreach_set('value',np.concatenate([r for r in rad]).astype(np.float32))
    cu.materials.append(mt); ob=bpy.data.objects.new(name,cu); col.objects.link(ob); return ob
hm=bpy.data.materials.new('hair'); hm.use_nodes=True; nt=hm.node_tree; hb=nt.nodes.new('ShaderNodeBsdfHairPrincipled'); hb.parametrization='MELANIN'
for k,v in {'Melanin':.86,'Melanin Redness':.55,'Roughness':.32,'Radial Roughness':.45,'Random Color':.3,'Coat':.1}.items(): hb.inputs[k].default_value=v
nt.links.new(hb.outputs[0],nt.nodes['Material Output'].inputs[0])
def unit(v): return v/np.linalg.norm(v,axis=-1,keepdims=True)
def hairline(d):  # d: unit direction from skull centre; positive = hair grows
    fr=np.clip(-d[...,1],0,1); return d[...,2]-(-.35+1.02*fr**1.3-.10*np.abs(d[...,0])*fr)
def ringlets(N,strn):
    G=[];R=[]; made=0; SC=np.array([0,.12,.2]); SR=np.array([.93,.97,.92])
    while made<N:
        d=unit(rng.normal(size=3)); hl=hairline(d)
        if hl<0: continue
        made+=1; root=SC+d*SR*.985; fr=np.clip(-d[1],0,1); L=rng.uniform(.72,1.02)*(.55 if hl<.16 and d[1]<-.25 else 1)*(1+.35*(d[2]<.1)); n=64; t=np.linspace(0,1,n)[:,None]
        out=unit(d*[1.0,1,1]+[0,.55*fr,.42*fr+.10]+rng.normal(size=3)*.2)
        c=root+out*L*.78*(1-(1-t)**1.6)+np.array([0,0,-1])*L*(.42+.35*(d[2]<.1))*t**2.2
        # keep the face clear
        cc=np.array([0,.15,.12]); w=c-cc; ln=np.linalg.norm(w*[1,1,1.02],axis=1,keepdims=True); mx=1.62+.12*rng.normal(); c=cc+w*np.minimum(1,(mx+.25*np.tanh((ln-mx)/.25*(ln>mx)))/ln)
        q=c.copy(); e=np.maximum(0,1.04-np.linalg.norm((q-SC)/(SR*1.05),axis=1))[:,None]; q+=unit(q-SC)*e*1.0
        f=(q[:,1]<-.35)&(q[:,2]<.62); lim=.80+.06*np.clip((.62-q[:,2])/.5,0,1); s=np.sign(q[:,0]+1e-6+d[0]); q[f,0]=(s*np.maximum(np.abs(q[:,0]),lim))[f]
        k=np.ones(5)/5; q=np.stack([np.convolve(np.pad(q[:,i],2,'edge'),k,'valid') for i in range(3)],1); q[0]=root
        T=unit(np.gradient(q,axis=0)); a=unit(np.cross(T,[.31,.2,.93])); b=np.cross(T,a)
        turns=rng.uniform(4.5,6.5)*L; ph=rng.uniform(0,6.28); hand=rng.choice([-1,1]); rr=rng.uniform(.052,.078)*np.minimum(1,t*5+.15)*(1-.35*t)
        for _ in range(strn):
            o=rng.normal(size=2)*.32; w=hand*(2*np.pi*turns*t)+ph+o[0]*1.1; k=rr*(1+.22*o[1])
            p=q+k*(np.cos(w)*a+np.sin(w)*b)+T*(rng.normal()*.022)+np.cumsum(rng.normal(size=(n,3))*.0012,0)
            G.append(p+H); R.append(.0052*(1-.6*t[:,0]**3))
    return G,R
FINE=PX>=600
SC=np.array([0,.12,.2]); SR=np.array([.93,.97,.92])
from scipy.interpolate import CubicSpline
def path(pts,n=220):
    P=np.array(pts,float); k=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; return CubicSpline(k/k[-1],P)(np.linspace(0,1,n))
def braid(pts,w,strn=60,flat=.62,taper=.45,tail=.16,up=(0,-1,.05)):
    """three-strand braid along a path (head space); w = half width. Returns strands and radii"""
    c=path(pts); n=len(c); t=np.linspace(0,1,n)[:,None]; Ls=np.linalg.norm(np.diff(c,axis=0),axis=1).sum(); T=unit(np.gradient(c,axis=0))
    nr=np.array(up,float); nr=unit(nr-(T@nr)[:,None]*T); sd=np.cross(T,nr); W=w*(1-taper*t**1.5); ph=2*np.pi*Ls/(w*4.6)*t; G=[];R=[]
    for k in range(3):
        a=ph+k*2*np.pi/3; ctr=c+W*.62*np.sin(a)*sd+W*flat*.62*np.sin(2*a)*nr
        for _ in range(strn):
            o=np.sqrt(rng.uniform())*np.array([math.cos(q:=rng.uniform(0,6.28)),math.sin(q)]); tw=1.2*a
            G.append(ctr+W*.5*((o[0]*np.cos(tw)-o[1]*np.sin(tw))*sd+(o[0]*np.sin(tw)+o[1]*np.cos(tw))*nr*.85)+np.cumsum(rng.normal(size=(n,3))*.0006,0)+H); R.append(np.full(n,.0065))
    if tail:   # curly tuft after the tie
        for _ in range(strn*2):
            m=30; u=np.linspace(0,1,m)[:,None]; d=unit(T[-1]*1.1+rng.normal(size=3)*.42); l=tail*rng.uniform(.8,1.7); f=rng.uniform(0,6.28)
            G.append(c[-1]+d*l*u*1.2+.028*u**.5*np.c_[np.cos(14*u+f),np.sin(14*u+f),np.sin(9*u+f)]+H); R.append(.0055*(1-.6*u[:,0]))
    return G,R
def slick(target,sel,N,lift=.05):
    """hair combed over the skull from everywhere sel(d) holds to a gather direction"""
    G=[];R=[]; made=0; tg=unit(np.array(target,float))
    while made<N:
        d=unit(rng.normal(size=3))
        if hairline(d)<0 or not sel(d): continue
        made+=1; n=40; t=np.linspace(0,1,n)[:,None]; om=math.acos(np.clip(d@tg,-.999,.999)); e=t**1.05
        q=(np.sin((1-e)*om)*d+np.sin(e*om)*tg)/math.sin(om); h=1.0+lift*(1+.6*rng.uniform())*np.minimum(1,t*6+.1)
        w=.016*np.sin(t*rng.uniform(26,40)*om/1.6+3*d[0]+5*d[2]+rng.uniform(0,1.6))*np.minimum(1,t*8)
        G.append(SC+q*SR*(h+w)+np.array([0,0,1])*w+H); R.append(np.full(n,.0060))
    return G,R
def tie(c,r,mt,flower=True):
    c=np.array(c,float); mesh('tie',lambda p:np.sqrt((np.hypot(p[...,0],p[...,1])-r)**2+p[...,2]**2)-.042,(-r-.06,-r-.06,-.05),(r+.06,r+.06,.05),.012,mt).location=c+H
    if flower: mesh('hbow',bow((0,0,0),.36),(-.4,-.12,-.3),(.4,.12,.2),.009,mt).location=c+H+[0,-r-.05,0]
def add(*parts):
    G=[g for q in parts for g in q[0]]; strands('hair',G,[g for q in parts for g in q[1]],hm)
def baby(N=70):   # soft little curls along the front hairline
    G=[];R=[]; k=0
    while k<N:
        d=unit(rng.normal(size=3)*[1,1,1])
        if not(0<hairline(d)<.07 and d[1]<-.2): continue
        k+=1; f=rng.uniform(0,6.28); rr=rng.uniform(.02,.035); t=np.linspace(0,1,30)[:,None]; c=SC+d*SR*1.015; a=unit(np.cross(d,[0,0,1])); b=np.cross(d,a)
        for _ in range(8): G.append(c+rr*(1+.2*rng.normal())*((np.cos(9*t+f)-math.cos(f))*a+(np.sin(9*t+f)-math.sin(f))*b)-t*np.array([0,.02,.05])+H); R.append(.004*(1-.6*t[:,0]))
    return G,R
rib=mat('ribbon','#e0366f',.4,Sheen_Weight=.5)
if not WANT('hair','close'): pass
elif HAIR=='curls': strands('hair',*ringlets(1500,30 if FINE else 16),hm)
elif HAIR=='two':
    B=[[(s*.86,.2,-.28),(s*1.06,.05,-.55),(s*1.06,-.25,-1.0),(s*1.0,-.48,-1.5),(s*.98,-.6,-2.05)] for s in (-1,1)]
    add(*[slick((s*.92,.1,-.52),lambda d,s=s:d[0]*s>.012,5200) for s in (-1,1)],*[braid(b,.215,110) for b in B],baby())
    for b in B: tie(b[-1],.13,rib)
elif HAIR=='side':
    B=[(.3,1.12,-.12),(.80,.82,-.42),(1.06,.32,-.66),(1.08,-.18,-1.0),(.92,-.52,-1.55),(.80,-.64,-2.15)]
    add(slick((.30,.95,-.22),lambda d:True,9500),braid(B,.27,150),baby()); tie(B[-1],.15,rib)
elif HAIR=='beads':
    cols=[mat('bead%d'%i,c,.12,Coat_Weight=1.) for i,c in enumerate(('#ff5c8d','#ffc93c','#5cc6e8','#a97be0','#ffffff'))]; parts=[baby(40)]; k=0
    roots=[]
    for ring,(el,n) in enumerate(((1.25,7),(.86,15),(.45,21),(.08,24),(-.22,22))):
        for i in range(n):
            a=2*np.pi*(i+.5*(ring%2))/n; d=np.array([math.sin(a)*math.cos(el),-math.cos(a)*math.cos(el),math.sin(el)])
            if hairline(d)>.03: roots.append((d,ring))
    for d,ring in roots:
        h=d.copy(); h[2]=0; h=unit(h+[1e-3,0,0]); sx=1 if d[0]>=0 else -1
        if h[1]<-.25: h=unit(np.array([sx*(.8+.35*abs(h[0])),-.30+.25*ring/4,0]))   # front braids sweep to the sides
        R0=1.12+.05*(4-ring)+rng.uniform(0,.05); L=rng.uniform(1.25,1.5); top=SC+d*SR*1.0
        P=[top]; mid=unit(d*.6+h*.8+[0,0,.25]); P.append(SC+mid*SR*(1.1+.04*(4-ring))) if d[2]>.25 else None
        P+= [np.array([h[0]*R0,.12+h[1]*R0,.0]) if d[2]>.02 else top+h*.1+[0,0,-.12],np.array([h[0]*(R0+.05),.12+h[1]*(R0+.03),-.6]),np.array([h[0]*(R0+.06),.12+h[1]*(R0+.02),-L])]
        parts.append(braid(P,.072,16 if FINE else 9,tail=0,taper=.15,up=(h[0],h[1],.3)))
        for q in range(3):
            o=mesh('bead',lambda p:np.sqrt((np.hypot(p[...,0],p[...,1])-.045)**2+(p[...,2]*.8)**2)-.04,(-.1,-.1,-.06),(.1,.1,.06),.012,cols[(k+q)%5]); o.location=P[-1]+H-[0,0,.03+.092*q]
        k+=1
    add(slick((0,.95,.25),lambda d:True,5000,.004),*parts)
elif HAIR=='crown':
    a=np.linspace(-2.0,2.0,13); C=[(1.03*math.sin(x),-.30+.30*(1-math.cos(x))*.5,.24+1.0*math.cos(x)) for x in a]
    G,R=ringlets(1300,30 if FINE else 16); keep=[i for i,g in enumerate(G) if (g[0]-H)[1]>.02 or (g[0]-H)[2]<.25]
    add(slick((0,-.12,1),lambda d:d[1]<.05 and d[2]>.1,4200,.02),([G[i] for i in keep],[R[i] for i in keep]),braid(C,.17,100,tail=0,taper=0,up=(0,-.75,.65)),baby())
# scalp so no skin shows through
sm=mat('scalp','#1d110c',.8)
n,m=140,280; A=np.linspace(0,np.pi,n)[:,None]; B=np.linspace(0,2*np.pi,m,endpoint=False)[None]
D=np.stack([np.sin(A)*np.cos(B),np.sin(A)*np.sin(B),np.cos(A)*np.ones_like(B)],-1).reshape(-1,3)
ok=hairline(D)>(.13 if HAIR=='curls' else .06); Fc=[f for i in range(n-1) for j in range(m) for f in [[i*m+j,(i+1)*m+j,(i+1)*m+(j+1)%m,i*m+(j+1)%m]] if all(ok[f])]
if WANT('hair','close'): poly('scalp',D*np.array([.93,.97,.92])*1.004+[0,.12,.2]+H,Fc,sm)
# brows and lashes
G=[];R=[]; hf=lambda x,z:front(x,z,lambda p:smin(base(p),sph(mir(p),EC,ER+.034),.045))
edge=lambda u:(EX+EW*u, EZ+.02*u+EU*(1-abs(u)**2.3)+.004)
for s in (-1,1):
    t=np.linspace(0,1,24); X=.17+.40*t; Z=.315+.085*np.sin(t*2.5)-.035*t; Z=Z-.115*(1-t)**1.2+.03*t if EXPR=='pout' else Z; G.append(np.c_[s*X,hf(X,Z)-.008,Z]+H); R.append(.030*np.sin(np.pi*np.clip(t*.86+.1,0,1))**.7)
    if EXPR=='sleep':
        ez=lambda u:EZ-.10+.09*u*u
        u=np.linspace(-.9,.9,40); X=EX+EW*u; G.append(np.c_[s*X,hf(X,ez(u))-.006,ez(u)]+H); R.append(.017*np.minimum(1,(1-np.abs(u))*6+.2))
        for u0 in (-.4,0,.4,.75):
            t=np.linspace(0,1,10); X=EX+EW*u0+.06*u0*t; Z=ez(u0)-.085*t; G.append(np.c_[s*X,hf(X,Z)-.006-.05*t,Z]+H); R.append(.012*(1-t)**.7)
        continue
    u=np.linspace(-.97,.99,40); X=EX+EW*u; Z=EZ+.02*u+EU*(1-abs(u)**2.3); G.append(np.c_[s*X,hf(X,Z)-.004,Z]+H); R.append(.017*(.45+.55*(u+1)/2)*np.minimum(1,(1-np.abs(u))*8+.3))
    for u,l in ((.5,.10),(.74,.12),(.93,.115)):
        x,z=edge(u); y=float(hf(x,z)); t=np.linspace(0,1,12); G.append(np.c_[s*(x+l*(.95*t)),y-l*.45*t,z+l*(.15*t+.65*t**2)]+H); R.append(.014*(1-t)**.7)
if not OPEN:
    X=np.linspace(-.13,.13,30); Z=MZ-.0-4.2*X*X if EXPR=='pout' else MZ-.03+2.2*X*X; G.append(np.c_[X,front(X,Z)-.004,Z]+H); R.append(.011*np.minimum(1,(1-np.abs(X)/.13)*5+.25))
strands('brow',G,R,mat('brow','#2c1810',.6))
# green flower headband
green=mat('green','#17a35a',.5,Sheen_Weight=.5); lime=mat('lime','#3ccf86',.55,Sheen_Weight=.5,Subsurface_Weight=.1)
def flower3(c,nrm,r,mt):
    nrm=unit(np.array(nrm,float)); a=unit(np.cross(nrm,[0,1,.2])); b=np.cross(nrm,a)
    for lay,(k,sc,lift) in enumerate(((6,1,.0),(5,.72,.1),(3,.42,.2))):
        for j in range(k):
            an=2*np.pi*(j+.5*lay)/k; u=np.linspace(0,1,10); v=np.linspace(-1,1,9); U,W=np.meshgrid(u,v,indexing='ij')
            wid=.78*np.sqrt(np.clip(1-((U-.6)/.62)**2,0,1))*np.clip(U*3+.15,0,1); x=r*sc*U; y=r*sc*wid*W; z=r*(lift+sc*(.25*U+.5*U**2-.12*np.cos(W*2.2)+.05*np.sin(W*7+j)*U))
            P=c+(x*math.cos(an)-y*math.sin(an))[...,None]*a+(x*math.sin(an)+y*math.cos(an))[...,None]*b+z[...,None]*nrm
            F=[[i*9+q,i*9+q+1,(i+1)*9+q+1,(i+1)*9+q] for i in range(9) for q in range(8)]; o=poly('petal',P.reshape(-1,3),F,mt); o.modifiers.new('s','SOLIDIFY').thickness=.008; o.modifiers.new('b','SUBSURF').render_levels=1
def curve(name,P,rad,mt):
    cu=bpy.data.curves.new(name,'CURVE'); cu.dimensions='3D'; cu.bevel_depth=rad; cu.bevel_resolution=3; sp=cu.splines.new('POLY'); sp.points.add(len(P)-1)
    for i,q in enumerate(P): sp.points[i].co=(*q,1)
    ob=bpy.data.objects.new(name,cu); cu.materials.append(mt); col.objects.link(ob)
K=1. if FIT=='curls' else .84
bandp=lambda a,g=1.:np.array([1.27*K*g*math.sin(a),-.5+.12*(1-K)*5,.2+1.13*K*g*math.cos(a)])+H
arc=lambda A,n=60:[bandp(-A+2*A*i/n) for i in range(n+1)]
def fly3(c,s,m1,m2,yaw=0,roll=0):
    from mathutils import Matrix
    M=Matrix.Rotation(yaw,4,'Z')@Matrix.Rotation(roll,4,'Y')
    for f,mt in ((lambda q:np.minimum(1e9,ell(np.stack([(q[...,0]-.5)*.82+(q[...,2]-.3)*.57,q[...,1]+.35*q[...,0],-(q[...,0]-.5)*.57+(q[...,2]-.3)*.82],-1),(0,0,0),(.56,.05,.38))),m1),(lambda q:ell(q,(.36,-.12,-.36),(.33,.06,.32)),m2),(lambda q:ell(q,(.55,-.24,.36),(.17,.05,.12)),mat('fw','#ffffff',.4)),(lambda q:cap(q,(0,0,-.42),(0,0,.4),.05,.075),mat('fb','#54183f',.4))):
        o=mesh('petal',lambda p:f(mir(p)),(-1.15,-.55,-.8),(1.15,.2,.85),.03,mt); o.matrix_world=Matrix.Translation(Vector(c))@M@Matrix.Scale(s,4)
    for q in (-1,1): curve('petal',[tuple(np.array(c)+s*np.array(M.to_3x3()@Vector((q*.22*t,-.05,.4+.32*t-.1*t*t)))) for t in np.linspace(0,1,8)],.012,mat('fb','#54183f',.4))
def heartat(c,r,mt,name='petal'): mesh(name,lambda p:heart3(p,(0,0,0),r),(-r*1.3,)*3,(r*1.3,)*3,r/16,mt).location=c
if (LAYER=='flair') or (LAYER=='all' and HAIR=='curls'):
    F=FLAIR
    if F==0:
        curve('band',arc(1.25),.06,green)
        for i,a in enumerate((-.62,-.31,0,.31,.62)): flower3(bandp(a)+[0,-.12,.07],[math.sin(a),-1.1,math.cos(a)],.2 if i%2 else .24,[lime,green][i%2])
    if F==1: m1=mat('bb','#ff4f86',.35,Sheen_Weight=.5); mesh('petal',bow((0,0,0),1.0),(-1.05,-.3,-.85),(1.05,.4,.5),.016,m1).location=bandp(0)+[0,-.1,.1]
    if F==2:
        curve('band',arc(1.35),.035,mat('vine','#2f9e57',.6)); cs=[mat('c%d'%i,c,.55,Sheen_Weight=.4) for i,c in enumerate(('#ff5c8d','#ffffff','#a97be0','#ffc93c'))]
        for i,a in enumerate(np.linspace(-1.15,1.15,10)): flower3(bandp(a)+[0,-.08,.03],[math.sin(a),-1.3,math.cos(a)],.17+.03*(i%2),cs[i%4])
    if F==3:
        fly3(bandp(-.72)+[0,-.28,-.1],.33,mat('f1','#ff7fb8',.4),mat('f2','#ffc93c',.4),.2,-.4); fly3(bandp(.62)+[0,-.28,-.05],.38,mat('f3','#4fc0ea',.4),mat('f4','#b48cf0',.4),-.3,.35); fly3(bandp(-.05)+[0,-.24,0],.27,mat('f5','#a97be0',.4),mat('f6','#ff8bc0',.4),0,.1)
    if F==4:
        rd=mat('hr','#f0305f',.2,Coat_Weight=1.); curve('band',arc(1.3),.05,rd)
        for q in (-1,1): b0=bandp(q*.32); curve('petal',[tuple(b0+[q*.12*t+.045*math.cos(38*t),.045*math.sin(38*t),.42*t]) for t in np.linspace(0,1,90)],.012,rd); heartat(b0+[q*.13,0,.56],.2,rd)
    if F==5:
        n=121; V=[]
        for i in range(n): a=-.85+1.7*i/(n-1); u=abs(((a/.34)+.5)%1-.5)*2; h=.06+(.34*(1-abs(a)/1.15))*(1-u)**1.25; b0=bandp(a); d=np.array([math.sin(a),0,math.cos(a)]); V+=[b0+[0,-.1,0]-d*.03,b0+[0,-.12,0]+d*h]
        o=poly('petal',np.array(V),[[2*i,2*i+1,2*i+3,2*i+2] for i in range(n-1)],gold); o.modifiers.new('s','SOLIDIFY').thickness=.03
        for k in range(-2,3): a=.34*k; h=.06+.34*(1-abs(a)/1.15); b0=bandp(a); d=np.array([math.sin(a),0,math.cos(a)]); mesh('petal',lambda p:sph(p,(0,0,0),.05),(-.06,)*3,(.06,)*3,.008,mat('j','#ff5c8d',.1,Coat_Weight=1.)).location=b0+[0,-.12,0]+d*h; heartat(b0+[0,-.15,0]+d*.07,.055,mat('j','#ff5c8d',.1,Coat_Weight=1.))
if HAIR=='crown' and WANT('hair','close'):
    pk,wh,li=mat('fp','#ff5c8d',.55,Sheen_Weight=.4),mat('fw','#ffffff',.6,Sheen_Weight=.4),mat('fl','#a97be0',.55,Sheen_Weight=.4)
    for i,a in enumerate((-1.2,-.72,-.25,.25,.72,1.2)):
        q=np.array([1.03*math.sin(a),-.30+.15*(1-math.cos(a)),.24+1.0*math.cos(a)]); nv=np.array([math.sin(a),-1.1,math.cos(a)*.8]); flower3(q+unit(nv)*.15+H,nv,.15,[pk,wh,li][i%3])
if LAYER=='extra':
    if EXTRA<2:
        A,B,Cc=[('#b48cf0','#8f63d8','#ffb3d1'),('#ff4a60','#e02f48','#33202c')][EXTRA]; m1,m2,m3=mat('w1',A,.35,Coat_Weight=.5),mat('w2',B,.35,Coat_Weight=.5),mat('w3',Cc,.35)
        def rotell(q,c,rr,an): x,z=q[...,0]-c[0],q[...,2]-c[2]; return ell(np.stack([x*math.cos(an)+z*math.sin(an),q[...,1]-c[1],-x*math.sin(an)+z*math.cos(an)],-1),(0,0,0),rr)
        for f,m in ((lambda p:rotell(mir(p),(1.05,.7,4.25),(1.0,.05,.62),.5),m1),(lambda p:rotell(mir(p),(.8,.74,3.0),(.72,.05,.5),-.6),m2),(lambda p:np.minimum(rotell(mir(p),(1.35,.63,4.45),(.3,.04,.2),.5),np.minimum(rotell(mir(p),(.98,.67,2.88),(.2,.04,.2),0),rotell(mir(p),(.85,.64,4.05),(.16,.04,.13),.5))),m3)): mesh('wing',f,(-2.2,.5,2.2),(2.2,.85,5.4),.02,m)
    if EXTRA==2:
        fr=mat('gf','#f0305f',.15,Coat_Weight=1.); ln=mat('gl','#ff5c8d',.05,Alpha=.38,Coat_Weight=1.)
        def h2(p,r): x=(np.abs(p[...,0])-EX-.005)/r*1.15; z=(p[...,2]-EZ+.0)/r*1.15; return (x*x+z*z-1)**3-x*x*z**3
        Y=-.965; bx=((-.95,-1.1,-.6),(.95,-.8,.5))
        mesh('petal',lambda p:np.maximum(np.maximum(h2(p,.40),-h2(p,.335)),(np.abs(p[...,1]-Y)-.025)*3),*bx,.01,fr).location=H; mesh('petal',lambda p:np.maximum(h2(p,.35),(np.abs(p[...,1]-Y)-.006)*8),*bx,.008,ln).location=H
        curve('petal',[tuple(H+[x,Y,EZ+.13+.03*math.cos(x*20)]) for x in np.linspace(-.07,.07,9)],.025,fr)
    if EXTRA==3: ringt('petal',.05,.33,.40,4.52,.018,gold,.16); heartat((0,-.40,4.27),.12,mat('nh','#f0305f',.12,Coat_Weight=1.))
# ---------- set, light, camera ----------
bg=mat('bg','#cdb6f0',.9)
yy=[(-9,0),(3,0)]+[(3+2.5*math.sin(a),2.5-2.5*math.cos(a)) for a in np.linspace(.1,1.57,14)]+[(5.5,16)]
V=np.array([[x,y,z] for y,z in yy for x in (-16,16)])
if LAYER=='all': poly('bg',V,[[2*i,2*i+1,2*i+3,2*i+2] for i in range(len(yy)-1)],bg)
def area(loc,to,size,e,c):
    l=bpy.data.lights.new('l','AREA'); l.shape='DISK'; l.size=size; l.energy=e; l.color=c; o=bpy.data.objects.new('l',l); o.location=loc; o.rotation_euler=(Vector(to)-Vector(loc)).to_track_quat('-Z','Y').to_euler(); col.objects.link(o)
area((-5,-8,10),(0,0,5),4,1100,(1,.93,.84)); area((7,-7,6),(0,0,4),6,380,(.9,.88,1)); area((3,4,10.5),(0,0,6),3,700,(1,.85,.9)); area((-4,3.5,8),(0,0,6),2.5,350,(1,.9,.8))
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.85,.82,1,1); w.node_tree.nodes['Background'].inputs[1].default_value=.35
cam=bpy.data.cameras.new('c'); co=bpy.data.objects.new('c',cam); col.objects.link(co); sc.camera=co; cam.sensor_fit='VERTICAL'; cam.sensor_height=24
loc,to,cam.lens=((-1.6,-24,5.0),(0,0,3.68),65) if VIEW=='full' else ((0,-13,5.7),(0,0,5.45),84) if LAYER=='close' else ((-.9,-13,6.0),(0,0,5.6),88)
co.location=loc; co.rotation_euler=(Vector(to)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
if LAYER!='all':
    HEAD={'head','eye','spark','teeth','brow'}; BODY={'body','sock','bodice','skirt','hem','tulle','sash','sleeve','bow','collar','pj'}
    show,hold={'body':(BODY,()),'face':(HEAD,()),'hair':({'hair','scalp','tie','hbow','bead','petal'},HEAD|BODY),'shoe':({'shoe','sole'},BODY),'flair':({'band','petal'},HEAD),'extra':({'wing','petal'},()),'close':(HEAD|BODY|{'hair','scalp','tie','hbow','bead','petal'},())}[LAYER]
    for ob in col.objects:
        k=ob.name.split('.')[0]
        if ob.type in('LIGHT','CAMERA'): continue
        if k in hold: ob.is_holdout=True
        elif k not in show: ob.hide_render=True
    sc.render.film_transparent=True; sc.render.image_settings.color_mode='RGBA'
if LAYER=='close':
    from bpy_extras.object_utils import world_to_camera_view as wv
    bpy.context.view_layer.update(); print('TEETH',[[round(q,4) for q in wv(sc,co,Vector(np.array([a,-.85,zz])+H))[:2]] for a,zz in ((-.19,MZ-.05),(-.066,MZ-.06),(.066,MZ-.06),(.19,MZ-.05),(-.11,MZ-MD+.045),(0,MZ-MD+.035),(.11,MZ-MD+.045))])
r=sc.render; r.engine='CYCLES'; c=sc.cycles; c.samples=SPP; c.use_denoising=True; c.max_bounces=6; c.transparent_max_bounces=4
bd={'shoe':(0,1,0,.32),'flair':(.1,.9,.55,1),'face':(.2,.8,.5,1),'hair':(0,1,.3,1)}.get(LAYER)
if bd: r.use_border=True; r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=bd
r.resolution_y=PX; r.resolution_x=int(PX*(.7 if VIEW=='full' else 1)); r.filepath=OUT; sc.view_settings.view_transform='AgX'; sc.view_settings.look='AgX - Punchy'; sc.view_settings.exposure=1.15
bpy.ops.render.render(write_still=True)
if '--save' in sys.argv: bpy.ops.wm.save_as_mainfile(filepath=OUT.rsplit('.',1)[0]+'.blend')
