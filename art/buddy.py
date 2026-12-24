"""Models and renders Buddy the dog as a transparent picture. usage: python buddy.py OUT.png full [height_px] [samples] [--mood=happy|sleep] [--tail=b] [--pose=lie]"""
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'girl.py')).read().split('# ---------- head ----------')[0])
from mathutils import Matrix
MOOD=opt('mood',''); HAPPY=MOOD in('happy','sleep'); SLEEP=MOOD=='sleep'; LIE=opt('pose','sit')=='lie'; TAIL=opt('tail','a')
WHITE,TAN,PATCH,PINK=lin('#f4ebe1'),lin('#cfa27c'),lin('#75614f'),lin('#e8a79c')
fur=mat('fur',rough=.75,vcol=True,Sheen_Weight=.35,Subsurface_Weight=.12,Subsurface_Scale=.06)
def rot(p,c,ax,an):
    q=p-np.array(c); i,j=[(1,2),(0,2),(0,1)][ax]; u=q[...,i]*math.cos(an)+q[...,j]*math.sin(an); v=-q[...,i]*math.sin(an)+q[...,j]*math.cos(an); r=q.copy(); r[...,i]=u; r[...,j]=v; return r
def blend(c,w,k): w=np.clip(w,0,1)[:,None]; return c*(1-w)+k*w
EY=np.array([.27,-.47,.10])
def ear(p): return ell(rot(mir(p),(.70,.0,.20),1,-.45),(0,0,0),(.27,.13,.17))
def headf(p):
    q=mir(p); d=smin(ell(p,(0,0,.02),(.66,.6,.54)),ell(q,(.3,-.28,-.2),(.3,.3,.26)),.2)
    d=smin(d,ell(p,(0,-.6,-.17),(.3,.36,.21)),.16); d=smin(d,ell(q,(.13,-.78,-.25),(.17,.19,.16)),.08); d=smin(d,ell(p,(0,-.62,-.38),(.2,.24,.1)),.08)
    d=smax(d,-cap(p,(0,-1.05,-.2),(0,-.98,-.42),.018,.018),.04); d=smin(d,sph(q,EY+[0,.06,0],.215),.05)
    if not HAPPY: d=smax(d,-np.maximum(np.hypot((q[...,0]-EY[0])/.155,(q[...,2]-EY[2])/.165)-1,p[...,1]+.45)*.16,.02)
    e=smin(cap(q,(.42,.05,.40),(.62,.03,.36),.12,.10),ear(p),.1); e=smax(e,-ell(rot(q,(.72,-.13,.17),1,-.45),(0,0,0),(.17,.07,.09)),.04)
    return smin(d,e,.08)
def headc(V):
    q=mir(V); c=np.tile(WHITE,(len(V),1)); x,y,z=V.T
    c=blend(c,(.38-np.hypot((x-.40)/1.05,(z-.03)/1.15))/.05*(y<.25),PATCH); c=blend(c,(q[:,0]-.52)/.06*(z>-.02)*(x<0),TAN); c=blend(c,(q[:,0]-.56)/.06*(z>.0)*(x>0),PATCH*1.15)
    c=blend(c,1.6-ell(rot(q,(.72,-.13,.17),1,-.45),(0,0,0),(.17,.07,.09))/.012-.6,PINK); return blend(c,.45*np.exp(-((np.abs(x)-.13)**2+(z+.40)**2)/.012)*(y<-.7),PINK)
H=Vector((-.95,-.75,.98 if not SLEEP else .80)) if LIE else Vector((0,-.12,2.72)); T=Matrix.Translation(H)@Matrix.Rotation(.12 if LIE else .20,4,'Y')@Matrix.Rotation(-.10,4,'Z')
def put(o): o.matrix_world=T@o.matrix_world; return o
put(mesh('head',headf,(-1.12,-1.1,-.65),(1.12,.7,.72),.014,fur,headc))
def ball(c,r,m,sq=(1,1,1),h=None): o=mesh('p',lambda p:ell(p,(0,0,0),np.array(sq)*r),(-r*1.25,)*3,(r*1.25,)*3,h or r/14,m); o.matrix_world=Matrix.Translation(Vector(c)); return put(o)
dark=mat('dark','#160c08',.08,Coat_Weight=1.); iris=mat('iris','#6b3d1e',.15,Coat_Weight=1.); eyew=mat('eyew','#f7f1ee',.2,Coat_Weight=1.); spark=mat('spark','#ffffff',.3,Emission_Color=(1,1,1,1),Emission_Strength=1.4); nose=mat('nose','#2e2626',.22,Coat_Weight=.7)
def surf(x,z):
    a,b=-1.4,0.
    for _ in range(24): m=(a+b)/2; a,b=(m,b) if headf(np.array([[x,m,z]]))[0]>0 else (a,m)
    return a
if HAPPY:
    for s in (-1,1):
        cu=bpy.data.curves.new('smile','CURVE'); cu.dimensions='3D'; cu.bevel_depth=.026; cu.use_fill_caps=True; sp=cu.splines.new('POLY'); X=np.linspace(-.135,.135,18); sp.points.add(17)
        for i,x in enumerate(X): z=EY[2]-.06+4.2*x*x if SLEEP else EY[2]+.06-5.5*x*x; sp.points[i].co=(s*EY[0]+x,surf(s*EY[0]+x,z)-.006,z,1)
        o=bpy.data.objects.new('smile',cu); cu.materials.append(dark); col.objects.link(o); put(o)
for s in () if HAPPY else (-1,1):
    c=EY*[s,1,1]; ball(c,.185,eyew); ball(c+[-.012*s,-.055,.0],.145,iris); ball(c+[-.012*s,-.098,.0],.112,dark); ball(c+[-.05,-.19,.055],.034,spark); ball(c+[.04,-.19,-.05],.016,spark)
ball((0,-.965,-.06),.125,nose,(1.15,.7,.8))
if not SLEEP: ball((0,-.80,-.50 if HAPPY else -.47),.13 if HAPPY else .10,mat('tongue','#f07f8e',.3,Coat_Weight=.4),(.85,.8,1.15) if HAPPY else (.85,.9,.7))
def bodyf(p):
    q=mir(p); d=smin(ell(p,(0,.12,1.45),(.50,.46,.78)),ell(p,(0,.3,.75),(.60,.58,.62)),.25); d=smin(d,cap(p,(0,.05,1.9),(0,-.05,2.45),.36,.33),.15)
    d=smin(d,ell(q,(.50,.22,.48),(.27,.48,.42)),.1); d=smin(d,ell(q,(.60,-.2,.13),(.17,.33,.13)),.08)
    d=smin(d,cap(q,(.25,-.18,1.45),(.25,-.34,.2),.19,.135),.1); d=smin(d,ell(q,(.25,-.45,.12),(.165,.24,.125)),.06)
    for k in (-.055,.055): d=smax(d,-cap(q,(.25+k,-.71,.05),(.25+k,-.64,.24),.012,.012),.03)
    return smin(d,smin(cap(p,(.35,.65,.35),(.95,.6,.45) if TAIL=='a' else (.9,.6,.62),.12,.09),cap(p,(.95,.6,.45) if TAIL=='a' else (.9,.6,.62),(1.18,.5,.9) if TAIL=='a' else (.92,.5,1.2),.09,.045),.05),.08)
def bodyc(V): x,y,z=V.T; c=np.tile(WHITE,(len(V),1)); c=blend(c,(.42-np.hypot(x+.62,(z-.75)*.8))/.08,TAN); return blend(c,.6*(z>.0)*(x>.84)*(z-.7)/.2,TAN)
def lief(p):   # lying on his tummy, front paws forward, body stretched to the viewer's right
    d=smin(ell(p,(.55,.25,.62),(1.0,.62,.56)),ell(p,(-.45,-.1,.66),(.55,.5,.55)),.25); d=smin(d,ell(p,(1.15,.15,.58),(.58,.62,.56)),.2)
    d=smin(d,cap(p,(-.45,-.2,.7),(-.9,-.6,.85),.40,.34),.2); d=smin(d,ell(p,(1.05,-.42,.36),(.50,.24,.34)),.1); d=smin(d,ell(p,(.72,-.66,.13),(.34,.15,.125)),.08)
    for x0,x1 in ((-.55,-.62),(-1.15,-1.30)):
        d=smin(d,cap(p,(x0,-.45,.24),(x1,-1.25,.14),.17,.13),.08); d=smin(d,ell(p,(x1,-1.42,.12),(.165,.22,.12)),.06)
        for k in (-.055,.055): d=smax(d,-cap(p,(x1+k,-1.66,.05),(x1+k,-1.58,.22),.012,.012),.03)
    return smin(d,cap(p,(1.6,.2,.4),(2.2,-.15,.12),.10,.05),.08)
def liec(V): x,y,z=V.T; c=np.tile(WHITE,(len(V),1)); c=blend(c,(.40-np.hypot(x-1.05,(z-.85)*.9))/.08,TAN); return blend(c,.6*(x-1.9)/.2,TAN)
if LIE: mesh('body',lief,(-1.6,-1.75,-.05),(2.4,1.0,1.5),.018,fur,liec)
else:
    mesh('body',bodyf,(-1,-.85,-.05),(1.35,1.05,2.9),.018,fur,bodyc)
steel=mat('steel','#c9ccd2',.2,Metallic=1.)
if not LIE:
    for i in range(38):
        a=i/38*2*math.pi; bpy.ops.mesh.primitive_torus_add(major_radius=.062,minor_radius=.02,major_segments=20,minor_segments=8,location=(.43*math.cos(a),.0+.43*math.sin(a),2.06+.12*math.sin(a)),rotation=(math.pi/2*(i%2)+.3,0,a+math.pi/2)); o=bpy.context.object; o.scale=(1.35,.9,1); o.data.materials.append(steel); o.data.shade_smooth()
    bpy.ops.mesh.primitive_torus_add(major_radius=.10,minor_radius=.02,location=(-.12,-.50,1.83),rotation=(math.pi/2,0,.2)); bpy.context.object.data.materials.append(steel); bpy.context.object.data.shade_smooth()
def area(loc,to,size,e,c):
    l=bpy.data.lights.new('l','AREA'); l.shape='DISK'; l.size=size; l.energy=e; l.color=c; o=bpy.data.objects.new('l',l); o.location=loc; o.rotation_euler=(Vector(to)-Vector(loc)).to_track_quat('-Z','Y').to_euler(); col.objects.link(o)
area((-4,-6,6),(0,0,2),3,640,(1,.96,.9)); area((5,-5,4),(0,0,1.5),5,170,(.92,.9,1)); area((2,4,5),(0,0,2),2.5,260,(1,.88,.9))
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; b=w.node_tree.nodes['Background']; b.inputs[0].default_value=(.88,.86,1,1); b.inputs[1].default_value=.4
cam=bpy.data.cameras.new('c'); co=bpy.data.objects.new('c',cam); col.objects.link(co); sc.camera=co; loc,to=((-1.2,-11,4.2),(.25,0,.72)) if LIE else ((-1.6,-11,2.5),(.08,0,1.66)); co.location=loc; co.rotation_euler=(Vector(to)-Vector(loc)).to_track_quat('-Z','Y').to_euler(); cam.sensor_fit='VERTICAL'; cam.sensor_height=24; cam.lens=62 if LIE else 72
r=sc.render; r.engine='CYCLES'; c=sc.cycles; c.samples=SPP; c.use_denoising=True; r.film_transparent=True; r.image_settings.color_mode='RGBA'; r.resolution_x=r.resolution_y=PX; r.filepath=OUT; sc.view_settings.view_transform='AgX'; sc.view_settings.look='AgX - Punchy'; sc.view_settings.exposure=.95
bpy.ops.render.render(write_still=True)
