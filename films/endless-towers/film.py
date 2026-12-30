"""The Endless Towers, 15 s sample. film.py still OUTDIR t... | film.py video OUT.mp4 startframe endframe (360 in all). Units: 720x1280 painting pixels."""
import sys,subprocess,numpy as np,cv2
cv2.setNumThreads(1); f32=np.float32; FPS=24; DUR=15.0; W,H=1080,1920
ss=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1)); sm=lambda a,b,x:(lambda u:u**3*(u*(6*u-15)+10))(np.clip((x-a)/(b-a),0,1))
P4=cv2.imread('plates/towers4x.png'); P2=cv2.resize(P4,(1440,2560),interpolation=cv2.INTER_AREA); L=np.load('plates/layers.npz')
def poly(p): m=np.zeros((1280,720),np.uint8); cv2.fillPoly(m,[np.array(p,np.int32)],255); return m
G=lambda a,s:cv2.GaussianBlur(a.astype(f32),(0,0),s)
hill=L['hill']; Yp,Xp=np.mgrid[0:1280,0:720].astype(f32)
town=poly([(118,740),(150,695),(330,690),(480,655),(560,612),(720,590),(720,1060),(560,1000),(600,880),(520,800),(400,786),(285,768)])
nowater=cv2.bitwise_or(cv2.bitwise_or(town,poly([(505,560),(545,500),(720,500),(720,612),(520,594)])),cv2.bitwise_or(poly([(0,606),(60,615),(108,636),(0,655)]),poly([(375,500),(430,500),(530,556),(470,564),(375,562)])))
water=G(np.where(nowater>0,0,L['water'])/255.,1.6)
# slow drift: smooth displacement fields (clouds, boats)
cl=L['cloud']/255.; cl[:,:130]=0; cl=np.maximum(cl,poly([(560,300),(720,290),(720,338),(580,340)])/255.); cloud=np.clip(G(cl,9)*1.5,0,1)
boats=[(254,820,30,17,1),(77,745,24,13,1),(125,664,20,-10,1),(377,611,18,9,1),(100,800,24,12,1)]
bf=np.zeros((1280,720),f32)
for x,y,r,d,_ in boats: q=np.hypot(Xp-x,(Yp-y)*.8); bf+=d*(1-ss(r*.6,r*2.6,q))
bt=np.zeros((1280,720),np.uint8)   # boats keep their shape: no ripple on them
for x,y,a,b in [(254,813,19,34),(77,743,14,24),(125,663,11,21),(377,609,10,17),(95,784,11,14),(110,810,14,20),(300,785,28,9),(362,796,30,8),(398,800,22,8),(475,818,32,8),(545,862,32,8),(575,874,32,9)]: cv2.ellipse(bt,(x,y),(a,b),0,0,360,255,-1)
water*=1-np.clip(G(bt/255.,3)*1.25,0,1)
# windows: small dark openings in bright walls -> time each one lights
def windows():
  g=cv2.cvtColor(P2,cv2.COLOR_BGR2GRAY); r=np.random.default_rng(5); Tm=np.full(g.shape,99,f32); A=np.zeros(g.shape,f32); n0=0
  sky=cv2.cvtColor(P2,cv2.COLOR_BGR2HSV)[...,1]
  tow=cv2.resize(poly([(40,480),(130,380),(240,260),(285,215),(345,140),(450,35),(500,180),(575,0),(720,0),(720,556),(540,548),(500,545),(400,540),(300,528),(60,503)]),(1440,2560))
  tn=cv2.resize(town,(1440,2560))
  for k,(reg,ks) in enumerate([(tow,9),(tn,9)]):
    cs=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(ks,ks))); bh=cs.astype(f32)-g
    loc=G(bh,14); m=((bh>np.maximum(1.9*loc,14 if k==0 else 30))&(cs>(105 if k==0 else 135))&(reg>0)).astype(np.uint8)
    n,l,st,c=cv2.connectedComponentsWithStats(m)
    for i in range(1,n):
      x,y,w,h,a=st[i]
      if a<3 or a>150 or w>14 or h>20 or w>h*1.5 or r.random()>(.62 if k==0 else .6): continue
      X=c[i][0]/2
      T=6.6+4.6*np.clip((X-40)/680,0,1)**.75+r.gamma(2,.28) if k==0 else 10.6+1.2*r.random()+.8*(1-X/720)
      s=l[y:y+h,x:x+w]==i; Tm[y:y+h,x:x+w][s]=T; A[y:y+h,x:x+w][s]=r.uniform(.55,1.15); n0+=1
  A[cv2.resize(cloud,(1440,2560))>.45]=0; A[cv2.resize(poly([(110,712),(200,722),(300,745),(345,770),(300,800),(110,770)]),(1440,2560))>0]=0
  # quay lamps
  q=np.array([(320,776),(360,783),(400,790),(440,796),(480,806),(520,819),(550,836),(575,858),(596,874)],f32)
  for i,(x,y) in enumerate(q): cv2.circle(Tm,(int(x*2),int(y*2-8)),2,11.2+.12*i,-1); cv2.circle(A,(int(x*2),int(y*2-8)),2,1.3,-1)
  return Tm,A,n0
TM,AM,NW=windows()
# stars: only where the painting is open sky
def starfield():
  h=P2.astype(f32); b,g,rr=h[...,0],h[...,1],h[...,2]; lum=h.mean(2); tx=G(np.abs(lum-G(lum,3)),3)
  k=((b-rr>22)&(tx<2.2)).astype(np.uint8); k[1000:]=0
  n,l,st,_=cv2.connectedComponentsWithStats(k); k=(l==l[40,40]).astype(np.uint8); k=cv2.morphologyEx(k,cv2.MORPH_CLOSE,np.ones((9,9))); k=cv2.erode(k,np.ones((13,13)))
  r=np.random.default_rng(12); out=[]
  while len(out)<520:
    x,y=r.uniform(0,720),440*r.random()**1.25
    if k[int(y*2),int(x*2)]: m=min(1.0,.16+.10*r.pareto(1.5)); out.append((x,y,m*(1-ss(300,450,y)*.8),r.uniform(6.8,11.8)+(1-m)*1.6,r.uniform(1.5,4),r.uniform(0,6.3),r.random()))
  return out,k
STARS,SKY=starfield()
# grass: where it grows, and the wind that crosses it
grass=poly([(0,900),(110,960),(220,985),(330,1010),(450,1035),(560,1075),(640,1100),(720,1125),(720,1280),(0,1280)])
still=poly([(140,1025),(190,1030),(215,1075),(250,1150),(300,1230),(325,1280),(170,1280),(205,1200),(195,1120),(160,1060)]); cv2.ellipse(still,(372,1080),(46,24),12,0,360,255,-1)
walker=poly([(112,832),(182,832),(190,945),(222,945),(222,1036),(120,1036)])
GM=np.clip(G(np.where((still>0)|(walker>0),0,grass)/255.,5),0,1); TM_=np.clip(G(np.where((grass>0)|(walker>0),0,255)/255.,5),0,1)
def gust(x,y,t):   # broad fronts run left to right down the slope; 0 calm .. ~1.7 strong
  a=noise(1,(x-145*t)*.085+y*.03,y*.11-t*1.1); b=noise(1,(x-215*t)*.19+40,y*.22+90)
  return np.clip(.55+.42*a+.20*b,0.04,1.8)
def blades():
  r=np.random.default_rng(21); B=[]
  while len(B)<2600:
    x=r.uniform(0,720); y=r.uniform(905,1284); yy0=min(int(y),1279)
    if grass[yy0,int(x)]==0 or still[yy0,int(x)] or walker[yy0,int(x)] or (110<x<224 and y<1056): continue
    dp=np.clip((y-890)/390,.12,1); L=(7+19*dp)*r.uniform(.55,1.25)*(1.25 if r.random()<.08 else 1)
    j=P2[max(0,2*yy0-24):2*yy0+4,max(0,int(2*x)-14):int(2*x)+14].reshape(-1,3).astype(f32)
    c=np.percentile(j,r.uniform(62,93),axis=0)[::-1]; c=c*np.array([1.02,1.03,.80])*r.uniform(.8,1.25); w0=np.clip(.45+.55*dp,.3,1)*r.uniform(.7,1.15)
    B.append((x,y,L,r.normal(.05,.30),r.uniform(.45,.85),r.uniform(7,13)/(.6+.6*dp),r.uniform(0,6.3),np.clip(c,6,215),w0,0))
  for i in range(70):   # a few big soft ones right in front of the lens
    x=r.uniform(-10,730); 
    if 165<x<330: continue
    B.append((x,1292,r.uniform(34,78),r.normal(.05,.26),r.uniform(.40,.65),r.uniform(4,6.5),r.uniform(0,6.3),np.array([20,27,15])*r.uniform(.7,1.5),2.0,1))
  B.sort(key=lambda b:b[1]); return B
def drawgrass(fg,t,cx,cy,w,sf):
  q=W/w*sf; ox=(160*(1-sf)-cx)*W/w+W/2; oy=(1280*(1-sf)-cy)*W/w+H/2
  bx=np.array([b[0] for b in BL],f32)[None]; by=np.array([b[1] for b in BL],f32)[None]
  g=gust(bx,by,t)[0]; g0=gust(bx,by,t-.22)[0]
  for big in (0,1):
    ov=np.zeros((H,W,3),np.uint8); al=np.zeros((H,W),np.uint8)
    for i,(x,y,L,b0,k,fr,ph,c,w0,bg) in enumerate(BL):
      if bg!=big: continue
      X0,Y0=x*q+ox,y*q+oy
      if X0<-90 or X0>W+90 or Y0<-20 or Y0-L*q>H+4: continue
      e=.35*g[i]+.65*g0[i]; th=b0+k*e+(.06+.13*g[i])*np.sin(fr*t+ph+x*.05); l=L*q   # lean + spring + flutter
      p=np.array([(0,0),(np.sin(th*.25)*.36,-np.cos(th*.25)*.36),(np.sin(th*.25)*.36+np.sin(th*.8)*.34,-np.cos(th*.25)*.36-np.cos(th*.8)*.34),(np.sin(th*.25)*.36+np.sin(th*.8)*.34+np.sin(th*1.45)*.30,-np.cos(th*.25)*.36-np.cos(th*.8)*.34-np.cos(th*1.45)*.30)])*l+(X0,Y0)
      # a smooth tapered leaf
      u=np.linspace(0,1,8)[:,None]; P=(1-u)**3*p[0]+3*u*(1-u)**2*p[1]+3*u*u*(1-u)*p[2]+u**3*p[3]; n=np.gradient(P,axis=0); n=np.stack([-n[:,1],n[:,0]],1); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-6
      hw=(.55*w0*q*.5*(1-u**1.6)+.32)*n; Q=np.round(np.concatenate([P+hw,(P-hw)[::-1]])*16).astype(np.int32)
      cc=c*(1+.16*(g[i]-.55)); cv2.fillPoly(ov,[Q],tuple(float(v) for v in np.clip(cc,0,255)),cv2.LINE_AA,4); cv2.fillPoly(al,[Q],255,cv2.LINE_AA,4)
    a=al.astype(f32)/255.; o=ov.astype(f32)/255.
    if big: a=G(a,2.6); o=G(o,2.6)
    fg=fg*(1-a[...,None]*(.9 if big else .82))+o*(.9 if big else .82)
  return fg
rn=np.random.default_rng(2); from scipy.ndimage import gaussian_filter
N1=[gaussian_filter(rn.standard_normal((256,256)),s,mode='wrap') for s in (2,5)]; N1=[np.pad(n/n.std(),(0,2),'wrap').astype(f32) for n in N1]   # seamless
def noise(i,u,v): return cv2.remap(N1[i],np.mod(u,256).astype(f32),np.mod(v,256).astype(f32),cv2.INTER_LINEAR)
BL=blades()
def tex(img,X,Y,k): return cv2.remap(img,((X+.5)*k-.5).astype(f32),((Y+.5)*k-.5).astype(f32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
def paint(X,Y,w):
  a=ss(390,520,w)
  o=0
  if a<1: o=o+tex(P4,X,Y,4).astype(f32)*(1-a)
  if a>0: o=o+tex(P2,X,Y,2).astype(f32)*a
  return (o/255.)[...,::-1]
xx,yy=np.meshgrid((np.arange(W)+.5)/W-.5,((np.arange(H)+.5)/H-.5)*H/W); xx=xx.astype(f32); yy=yy.astype(f32); GR=np.random.default_rng(9).standard_normal((H+64,W+64)).astype(f32)
def cam(t):
  u=sm(.9,10.2,t); w=np.exp(np.log(400)*(1-u)+np.log(700)*u)*(1-.012*t/15*(1-u)); w=min(w+16*ss(9,15,t),719); hh=w*H/W
  cx=200*(1-u)+360*u; cy=925*(1-u)+640*u; return np.clip(cx,w/2,720-w/2),np.clip(cy,hh/2,1280-hh/2),w,1+.17*(1-u)
def frame(t):
  cx,cy,w,sf=cam(t); d=sm(4.6,12.6,t); X=cx+xx*w; Y=cy+yy*w
  # far world
  sX=X-tex(bf,X,Y,1)*(t/15-.5); c=tex(cloud,X,Y,1); sX=sX+c*(9*(t/15-.5)+1.0*noise(1,X*.5+t*2,Y*.6)); sY=Y+c*.9*noise(1,X*.5,Y*.6+t*2)
  wa=tex(water,X,Y,1); dep=np.clip((Y-505)/330,.05,1.3); rip=noise(0,X/dep*.22+t*2.2,Y/dep**1.4*1.5-t*5)
  sX=sX+wa*rip*.75*dep; o=paint(sX,sY,w)
  sp=noise(0,X/dep*.5-t*3,Y/dep**1.3*2.6+t*4); o*=(1+wa*(.055*rip+.30*np.clip(sp-1.7,0,1.2)))[...,None]
  # dusk
  o*=1+(np.array([.40,.45,.70],f32)-1)*d
  up=np.exp(-((508-Y)/120)**2)*(Y<508)+np.exp(-((Y-508)/60)**2)*(Y>=508)*.55
  side=np.clip(1.15-X/560,.15,1); lum=o.mean(2); o+=(d*(1-.25*d)*up*side*(.35+lum))[...,None]*np.array([.52,.19,.10],f32)
  late=sm(8.2,13.8,t); o*=(np.array([1.,1.,1.],f32)-np.array([.34,.32,.24],f32)*late)   # a darker end
  # stars come out with the dark
  if t>6.8:
    q=W/w; lay=np.zeros((H,W,3),f32)
    for x,y,m,t0,fr,ph,hue in STARS:
      a=ss(t0,t0+1.6,t)*m*(1+.28*np.sin(t*fr+ph))
      if a<=.01: continue
      px,py=(x-cx)*q+W/2-.5,(y-cy)*q+H/2-.5; ix,iy=int(px),int(py)
      if not(9<ix<W-10 and 9<iy<H-10): continue
      yy_,xx_=np.mgrid[iy-8:iy+9,ix-8:ix+9]; d2=(xx_-px)**2+(yy_-py)**2; s0=.8+.5*m; v=a*(1.5*np.exp(-d2/(2*s0*s0))+(.16*np.exp(-d2/18) if m>.45 else 0))
      lay[iy-8:iy+9,ix-8:ix+9]+=v[...,None]*(np.array([.80,.88,1.]) if hue<.75 else np.array([1.,.88,.72]))
    o=o+lay
  # windows, their glow, their light on the water
  if t>6.4:
    lit=AM*np.clip((t-TM)/.35,0,1); lit=lit*(1+.35*np.exp(-np.clip(t-TM,0,9)/.5)*(t>TM)); lh=cv2.resize(lit,(720,1280),interpolation=cv2.INTER_AREA)
    gl=G(lh,2.2)*1.6+G(cv2.resize(lh,(180,320),interpolation=cv2.INTER_AREA),4.5).repeat(4,0).repeat(4,1)*2.6
    col=lh[250:556].sum(0); far=np.zeros((1280,720),f32); yb=512+58*np.clip((Xp[0]-60)/600,0,1)**1.4
    far=G((np.exp(-(Yp-yb)/ (26+.16*Xp))*(Yp>yb-4)*col),(2.2))*.022
    q=lh[700:880].copy(); near=np.zeros((1280,720),f32); sh=np.zeros((1280,720),f32); sh[700:880]=q
    for k in range(6,60,3): near+=np.roll(sh,k,0)*np.exp(-k/22)
    near=G(near,1.4)*.55
    br=np.clip(.75+.75*rip,0,2.2); T=lambda a,k=1:tex(a,sX,sY,k)
    warm=np.array([1.,.58,.22],f32); lw=T(lit,2); o=o*(1-.8*np.clip(lw,0,1))[...,None]+lw[...,None]*np.array([1.25,.76,.28],f32)
    o+=(T(gl)*(1-.6*wa)*.95)[...,None]*warm+((T(far)*1.9+T(near)*1.7)*wa*br)[...,None]*warm
  # birds
  if 4<t<14.5:
    ov=np.zeros((H,W),np.uint8); q=W/w
    for i in range(11):
      a=(i+1)//2; sd=1 if i%2 else -1; bx=560-26*(t-4)-a*9+(i*37%7); by=690-24*(t-4)+a*4.5*sd+(i*53%5)+3*np.sin(t*.8+i); x0,y0=(bx-cx)*q+W/2,(by-cy)*q+H/2; z=3.1*q*(1-.03*(t-4)); f=np.sin(t*9+i*1.7)
      pts=np.array([(x0-z,y0-z*.55*f),(x0-z*.35,y0-z*.18*f-z*.1),(x0,y0),(x0+z*.35,y0-z*.18*f-z*.1),(x0+z,y0-z*.55*f)])
      cv2.polylines(ov,[np.round(pts*16).astype(np.int32)],False,255,max(1,int(q*.55)),cv2.LINE_AA,4)
    o=o*(1-.85*ov[...,None]/255.)+ov[...,None]/255.*.85*np.array([.86,.86,.9])*(1-.45*d)
  # near hill, closer to us so it moves more
  FX=160+(X-160)/sf; FY=1280+(Y-1280)/sf
  body=np.exp(-(np.maximum(0,np.abs(FX-166)-46)/9)**2)*np.exp(-(np.maximum(0,np.abs(FY-935)-98)/9)**2)
  gm=tex(GM,FX,FY,1); tm=tex(TM_,FX,FY,1)*(1-body); dp=np.clip((FY-890)/390,.10,1); g=gust(FX,FY,t)
  tuft=noise(0,FX*1.05/(.45+.55*dp),FY*.22+t*1.6); flut=noise(0,FX*1.5-t*3,FY*.30+t*7)   # neighbouring tufts answer differently
  gx=gm*(.7+3.3*dp)*(-(g-.55)*1.25*(1+.45*tuft)-g*.34*flut)*.8
  gx=gx-tm*(.8*(gust(FX,FY,t)-.55)+.35*noise(0,FX*.30-t*4,FY*.35))*.8   # bushes only stir
  hem=np.exp(-((FX-150)/30)**2-((FY-935)/14)**2)*.55*np.sin(t*5+FY*.25); dog=np.exp(-((FX-203)/13)**2-((FY-955)/13)**2); lk=ss(6.2,7.2,t)
  FXs=FX+gx+hem+dog*1.9*lk; FYs=FY-.22*np.abs(gx)+dog*1.1*lk
  m=tex(hill,FXs,FYs,2).astype(f32)[...,None]/255.
  if m.max()>0:
    fg=paint(FXs,FYs,w/sf); fg*=(1+gm*.20*(g-.55))[...,None]; fg=drawgrass(fg,t,cx,cy,w,sf); fg*=1-.20*late; fg*=1+(np.array([.50,.52,.74],f32)-1)*d; o=o*(1-m)+fg*m
  # finish: soft bloom, vignette, grain, fades
  sb=cv2.resize(np.clip(o-.72,0,2).astype(f32),(270,480),interpolation=cv2.INTER_AREA); o=o+cv2.resize(G(sb,7),(W,H))*.35
  o=o*(1-.20*np.clip(np.hypot(xx,yy*.6)*1.6-.45,0,1)**1.5)[...,None]
  i=int(t*FPS); r=(i*37)%64,(i*23)%64; o=o+(GR[r[0]:r[0]+H,r[1]:r[1]+W]*.010)[...,None]
  return (np.clip(o*ss(0,.35,t+.12)*(1-ss(14.35,14.96,t)),0,1)*255+.5).astype(np.uint8)
if __name__=='__main__':
  if sys.argv[1]=='still':
    print('windows',NW)
    for t in map(float,sys.argv[3:]): cv2.imwrite(f'{sys.argv[2]}/t_{t:05.2f}.jpg',frame(t)[...,::-1],[1,93])
  else:
    a,b=map(int,sys.argv[3:5]); p=subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -c:v libx264 -preset medium -crf 13 -pix_fmt yuv420p {sys.argv[2]}'.split(),stdin=subprocess.PIPE)
    for i in range(a,b): p.stdin.write(frame(i/FPS).tobytes())
    p.stdin.close(); sys.exit(p.wait())
