"""The Last Light. film.py still OUT t...  |  film.py video OUT.mp4 start end"""
import sys,subprocess,numpy as np
from PIL import Image,ImageFilter,ImageDraw,ImageFont
from scipy.ndimage import map_coordinates,gaussian_filter
W,H,F,DUR=1080,1920,24,20.0; A1,B1=7.0,14.0; CATCH=9.5
f32=np.float32
def ss(x,a=0,b=1): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
def flick(t,s=0): return .5*np.sin(t*7.9+s)+.3*np.sin(t*13.3+1.7*s+1)+.2*np.sin(t*21.1+2+s)
yy,xx=np.mgrid[0:H,0:W].astype(f32)
def small(p): return Image.open(p).convert('RGB').resize((768,1360),Image.BOX)
def arr(im): return np.asarray(im).astype(f32)/255
class Plate:
  def __init__(s,p,masks): s.im=Image.open(p).convert('RGB');s.masks={k:Image.fromarray(v.astype(f32)) for k,v in masks.items()}
  def view(s,box,im=None): return arr((im or s.im).resize((W,H),Image.LANCZOS if box[2]-box[0]>270 else Image.BICUBIC,box=tuple(v*4 for v in box)))
  def mask(s,k,box): return np.asarray(s.masks[k].resize((W,H),Image.BILINEAR,box=tuple(box)))
def cam(c0,w0,c1,w1,u):
  w=np.exp(np.log(w0)+(np.log(w1)-np.log(w0))*u); k=(w-w0)/(w1-w0); cx=c0[0]+(c1[0]-c0[0])*k; cy=c0[1]+(c1[1]-c0[1])*k; h=w*16/9
  return (cx-w/2,cy-h/2,cx+w/2,cy+h/2)
def warp(im,reg,fn):
  """bend a small region of the 4x plate: fn(x,y)->(dx,dy) in 1x px, zero at the region's edge"""
  x0,y0,x1,y1=[v*4 for v in reg]; a=np.asarray(im.crop((x0,y0,x1,y1))).astype(f32)
  Y,X=np.mgrid[0:a.shape[0],0:a.shape[1]].astype(f32); x=reg[0]+X/4; y=reg[1]+Y/4; dx,dy=fn(x,y)
  o=np.stack([map_coordinates(a[...,c],[Y-dy*4,X-dx*4],order=1,mode='nearest') for c in range(3)],-1)
  im=im.copy(); im.paste(Image.fromarray(np.clip(o,0,255).astype('uint8')),(x0,y0)); return im
# ── plates and masks (masks in 768x1360 picture coordinates) ──
Y1,X1=np.mgrid[0:1360,0:768].astype(f32)
lake=arr(small('plates/lake4x.png')); hall=arr(small('plates/hall4x.png'))
rb=lambda a:a[...,0]-a[...,2]
WIN=[(440,434,443,440),(452,434,456,440),(443,466,445.5,474),(450,465,452,474),(456.5,466,458,474),(439,501,444.5,512),(446,499,451.5,511),(440,521,444.5,535),(446.5,521,451,535),(440,545,443.5,553),(446,545,451,553),(440.5,565,442.5,573),(446,565,449.5,573),(439.5,581,443,590),(445.5,581,450,590),
 (494,422,500,434),(496,438,499.5,447),(494,460,497,464),(493,479,497,484.5),(499,476,503.5,486),(493,500,497,509),(491.5,524,502,540),(526,411,530,420),(525,434,530,443),(524.5,484,528,491),(521,525,528,529),(519,535,528,544),(521,561,526,577),(472,558,476,567),(478,575,482,584),(545,615,550,637),(554,615,558,632),(498,643,502.5,656),(499,562,503,572),
 (591,404,593.5,410),(590,428,594,440),(591,456,595,468),(565,511,568,520),(620,606,625,619),(634,604,640.5,619),(652,603,655,612),(585,601,591,618),(592.5,602,596,610),(688,627,692,640),(632,550,634,562),(632,573,634,579),(678.5,561,680.5,568),(642,458,646,462),(650,470,652.5,474),(610,559,614,568)]
R=np.random.RandomState(5)
order=sorted(range(len(WIN)),key=lambda i:np.hypot((WIN[i][0]-497)*1.0,(WIN[i][1]-530)*.9)+R.rand()*45)
WT={i:14.4+2.9*(k/(len(WIN)-1))**.72 for k,i in enumerate(order)}
if __name__=='__main__':
  LK=Plate('plates/lake4x.png',{}); HL=Plate('plates/hall4x.png',{
   'warm':np.clip(gaussian_filter(np.clip(rb(hall)-.05,0,1)*5,3),0,1)*ss(Y1,930,1010),
   'snow':gaussian_filter((np.clip((hall[...,2]-hall[...,0]-.15)*9,0,1)*(Y1<745)).astype(f32),.8),
   'front':np.clip(gaussian_filter(((X1>352)&(Y1>1012)|((X1-352)**2/28**2+(Y1-1119)**2/14**2<1)|(Y1>1172)).astype(f32),1.6),0,1)})
  RS=np.random.RandomState(3); nz=gaussian_filter(RS.rand(512,512),6,mode='wrap'); nz=((nz-nz.min())/np.ptp(nz)).astype(f32)
  nf=gaussian_filter(RS.rand(512,512),2.2,mode='wrap'); nf=((nf-nf.min())/np.ptp(nf)).astype(f32)
  def samp(n,x,y): return map_coordinates(n,[np.mod(y,511),np.mod(x,511)],order=1,mode='wrap')
  # windows drawn once at 4x as separate small sprites (paint-like, uneven fill)
  WS=[]
  for i,(x0,y0,x1,y1) in enumerate(WIN):
    pad=3; w,h=int((x1-x0+2*pad)*16),int((y1-y0+2*pad)*16); m=Image.new('L',(w,h)); d=ImageDraw.Draw(m); p=pad*16; r=(x1-x0)*8
    d.rounded_rectangle((p,p,w-p,h-p+r),r,255); d.rectangle((0,h-p,w,h),fill=0)
    m=m.filter(ImageFilter.GaussianBlur(5)).resize((max(1,w//4),max(1,h//4)),Image.LANCZOS); a=arr(m); hh,ww=a.shape
    yv=np.linspace(0,1,hh)[:,None]; xv=np.linspace(-1,1,ww)[None]; n=.72+.5*nz[i*7:i*7+hh,i*5:i*5+ww]
    if x1-x0>=4: a=a*(1-.55*np.exp(-(xv/.09)**2))
    col=np.stack([np.full((hh,ww),1.),.30+.30*yv+0*xv,.04+.07*yv+0*xv],-1)*n[...,None]
    WS.append((x0-pad,y0-pad,a.astype(f32),col.astype(f32)))
  n=430; SX,SY,SZ,PH=RS.rand(n),RS.rand(n),RS.rand(n)**2.2,RS.rand(n)*6.28
  def snow(t,dens,wind=1.,zoom=1.):
    s=np.zeros((H,W),f32)
    for k in range(int(n*dens)):
      r=(.9+3.0*SZ[k])*zoom; x=(SX[k]*W+t*wind*(26+75*SZ[k])+11*np.sin(t*1.2+PH[k]))%(W+20)-10; y=(SY[k]*H+t*(70+190*SZ[k]))%(H+20)-10
      R_=int(r*2.6)+2; X=slice(max(0,int(x)-R_),max(0,int(x)+R_)); Y=slice(max(0,int(y)-R_),max(0,int(y)+R_))
      s[Y,X]=np.maximum(s[Y,X],np.exp(-(((xx[Y,X]-x)/r)**2+((yy[Y,X]-y)/(r*1.15))**2))*(.35+.4*SZ[k]))
    return s
  FT=ImageFont.truetype('fonts/IMFellEnglish.ttf',78)
  def text(lines,y0):
    m=Image.new('L',(W,H)); d=ImageDraw.Draw(m)
    for i,l in enumerate(lines): d.text((W/2,y0+i*96),l,font=FT,fill=255,anchor='mm')
    return arr(m)
  T1=text(['For a hundred winters,','one last light held on.'],262); T2=text(['Tonight, the castle woke.'],290)
  def halo(m): return gaussian_filter(m,14)*.9
  H1,H2=halo(T1),halo(T2)
  def lay(o,T,Hh,a):
    if a<=0: return o
    o=o*(1-np.clip(Hh*a*a*.8,0,.75))[...,None]; return o+(np.array([.90,.87,.80],f32)-o)*(T*a)[...,None]
  ICE=np.array([.74,.77,.96],f32); WARM=np.array([1.,.46,.12],f32)
  def pic(b): x0,y0,x1,y1=b; return x0+(xx+.5)/W*(x1-x0), y0+(yy+.5)/H*(y1-y0)
  def mist(o,px,py,t,amt,warm=0):
    m=np.exp(-((py-838)/34)**2)*samp(nz,px*.9-t*7,py*2.2)*samp(nz,px*.35-t*3+90,py+40)*2.4
    c=np.array([.36,.40,.80],f32)*(1-warm)+np.array([.62,.42,.50],f32)*warm
    return o+(m*amt)[...,None]*c*(1-o)
  def frame(t):
    if t<A1:
      u=t/A1; b=cam((394,687),726,(400,700),600,ss(u)*.6+u*.4)
      sw=np.sin(t*2.1)*.085; by=.45*np.sin(t*2.1+1)
      def fn(x,y):
        wl=np.exp(-(((x-310)/9)**4+((y-1044)/15)**4)); body=np.exp(-(((x-286)/22)**4+((y-1045)/42)**4))*np.clip((1092-y)/70,0,1)
        dx=wl*(-(y-1030)*sw)+body*.9*np.sin(t*1.05); dy=wl*((x-310)*sw)+body*by*.6; return dx,dy
      im=warp(LK.im,(236,990,346,1100),fn); o=LK.view(b,im); px,py=pic(b); fl=1+.16*flick(t)
      lx=310-14*sw; g=np.exp(-(((px-lx)/26)**2+((py-1047)/26)**2)); pool=np.exp(-(((px-306)/75)**2+((py-1104)/26)**2))
      o=o*(1+(pool*(.55*fl-.35))[...,None]*np.array([1.,.75,.45],f32))+(g*.17*fl)[...,None]*WARM
      wg=np.exp(-(((px-552.5)/7)**2+((py-440)/9)**2)); o=o*(1+(wg*(.35+.35*flick(t*.8,4)))[...,None])+(wg*.10*(1+.4*flick(t*.8,4)))[...,None]*WARM
      o=mist(o,px,py,t,.55); s=snow(t,.8,1.3); o=o+(ICE-o)*(s*.75)[...,None]
      o=lay(o,T1,H1,ss(t,.8,1.7)*(1-ss(t,5.4,6.2))); o=o*ss(t,0,.9)
    elif t<B1:
      q=t-A1; b=cam((398,1042),330,(384,712),716,ss(q/7*.93+.0)); L=.20+.10*ss(q,0,2.3)+.70*ss(t,CATCH,CATCH+.7)+.30*np.exp(-((t-CATCH-.45)/.35)**2)
      hot=ss(t,CATCH,CATCH+1.6); fl=flick(t); L=L*(1+(.05+.05*hot)*fl)
      amp=lambda y:np.clip((y-885)/40,0,1)*np.clip((1095-y)/50,0,1)
      im=warp(HL.im,(286,880,356,1100),lambda x,y:(amp(y)*np.exp(-((x-321)/20)**4)*(2.6*np.sin(y*.055+t*2.3)+1.4*np.sin(y*.11+t*3.4)),0*y))
      o=HL.view(b,im); px,py=pic(b); w=HL.mask('warm',b)
      lant=np.exp(-(((px-371)/38)**2+((py-1262)/40)**2)); k=1-w*(1-L)*.86*(1-.8*lant)
      o=o*(k[...,None]**np.array([.8,1.,1.15],f32)); o=o+(lant*.10*(1+.3*flick(t,2)))[...,None]*WARM
      # firelight thrown on the stone, the wolves and the floor
      d=np.hypot((px-328)/1.15,(py-1120)); fall=1/(1+(d/120)**2); fall=fall*(1-.5*HL.mask('front',b)*(1-ss(py,1130,1215)))
      o=o*(1+(hot*(1.25+.22*fl)*fall)[...,None]*np.array([1.7,.85,.35],f32))
      # flames in the grate, behind the hands
      hgt=(18+72*hot)*(1+.10*fl); v=(1168-py)/hgt; c=px-326
      wob=(samp(nz,px*1.3+7,py*1.1+t*95)-.5)*34*np.clip(v,0,1.4); nn=samp(nf,px*2.1+wob,py*1.05+t*150)*.65+samp(nz,px*2+wob,py*1.4+t*110)*.6
      wd=(26+12*hot)*np.clip(1.02-v,0,1)**.62; e=np.clip(1-((c+wob*.7)/np.maximum(wd,1e-3))**2,0,1)*(v<1.02)*ss(v+(nn-.6)*.10,-.02,.13)
      fz=np.clip(e*1.5+nn*1.15-.75-v*.75,0,1)*(e>0)*(1-HL.mask('front',b)); fz=fz*(.25+.75*hot)
      fc=np.stack([np.clip(fz*2.3,0,1),np.clip(fz*1.15-.20,0,.74),np.clip(fz*.8-.62,0,.20)],-1); o=o+(1-np.clip(o,0,1))*fc*.95
      sc=1080/(b[2]-b[0])
      for j in range(26):   # sparks up the flue
        r=np.random.RandomState(100+j); per=1.3+r.rand()*1.2; a=((t-CATCH)/per+r.rand()); cyc=np.floor(a); a-=cyc
        if t<CATCH+.1 or (t-CATCH)<per*a*.9: continue
        X=326+(r.rand()-.5)*38+np.sin(a*7+j)*7+(r.rand()-.5)*30*a; Y=1140-a*(110+r.rand()*120)
        sx,sy=(X-b[0])*sc,(Y-b[1])*sc; rr=max(1.3,.42*sc)
        if 8<sx<W-8 and 8<sy<H-8:
          q_=int(rr*3)+1; Sx=slice(int(sx)-q_,int(sx)+q_); Sy=slice(max(0,int(sy)-q_),int(sy)+q_)
          Sx=slice(max(0,Sx.start),Sx.stop); o[Sy,Sx]+=(np.exp(-((xx[Sy,Sx]-sx)**2+(yy[Sy,Sx]-sy)**2)/rr**2)*(1-a)**.7*1.1)[...,None]*np.array([1.,.55,.18],f32)
      s=snow(t,1.,.5,.95)*HL.mask('snow',b); o=o+(ICE-o)*(s*.8)[...,None]
      o=o*(.0+ss(t,A1-.01,A1+.3)*1.)
    else:
      q=t-B1; b=cam((546,560),330,(490,523),532,ss(q/6*.96+.02)); im=LK.im.copy(); glow=np.zeros((1360,768),f32); lit=0
      for i,(wx,wy,a,col) in enumerate(WS):
        g=ss(t,WT[i],WT[i]+.45)*(1+.35*np.exp(-((t-WT[i]-.4)/.22)**2))
        if g<=0: continue
        g*=.92+.08*flick(t*.8,i); X,Y=int(round(wx*4)),int(round(wy*4)); hh,ww=a.shape; bx=(X,Y,X+ww,Y+hh); base=arr(im.crop(bx)); m=(a*min(g,1.))[...,None]
        im.paste(Image.fromarray((np.clip(base*(1-m)+col*m*min(g,1.15),0,1)*255).astype('uint8')),(X,Y))
        x0,y0,x1,y1=WIN[i]; glow[int((y0+y1)/2),int((x0+x1)/2)]+=g*min(((x1-x0)*(y1-y0))**.5/6,1.6); lit+=g
      glow[439,552]+=.8; lit/=len(WS); o=LK.view(b,im)*(1.12+.16*lit); px,py=pic(b)
      g1=gaussian_filter(glow,2.4)*30; g2=gaussian_filter(glow,11)*150; G=lambda g:np.asarray(Image.fromarray(g.astype(f32)).resize((W,H),Image.BILINEAR,box=b))
      G1,G2=G(g1),G(g2); o=o*(1+(np.clip(G1*1.6+G2*2.4,0,5))[...,None]*np.array([1.5,.8,.35],f32))+(G1*.17+G2*.060)[...,None]*WARM
      # the ice answers: broken horizontal dabs under the castle
      col=np.zeros(768,f32)
      for i,(x0,y0,x1,y1) in enumerate(WIN): col[int((x0+x1)/2)]+=ss(t,WT[i]+.1,WT[i]+.7)*min(y1-y0,14)/10
      col=gaussian_filter(col,3.2)*3.4; row=samp(nz,py*0+9,py*9)*.0+samp(nz,px*.55,py*6.5+t*1.2)
      re=np.interp(px+(samp(nz,px*.4,py*4+t*2)-.5)*10,np.arange(768),col)*ss(row,.50,.72)*ss(py,872,892)*(1-ss(py,960,1015))
      o=o+(re*.40)[...,None]*WARM
      o=mist(o,px,py,t,.55,.55*lit); s=snow(t,.75,1.); o=o+((ICE-o)*(s*.7)[...,None])
      o=lay(o,T2,H2,ss(t,15.6,16.5)); o=o*(1-ss(t,19.2,19.95))
    v=1-.20*(((xx/W-.5)*1.5)**2+((yy/H-.5)*1.35)**2); o=o*v[...,None]
    o=o+(np.random.RandomState(int(t*1000)).standard_normal((H,W,1)).astype(f32))*.0045
    return (np.clip(o,0,1)*255+.5).astype('uint8')
  if sys.argv[1]=='still':
    for x in sys.argv[3:]: Image.fromarray(frame(float(x))).save(f'{sys.argv[2]}/t_{float(x):05.2f}.jpg',quality=93)
  else:
    a,b=int(sys.argv[3]),int(sys.argv[4])
    p=subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {F} -i - -c:v libx264 -threads 1 -preset fast -crf 12 -pix_fmt yuv420p {sys.argv[2]}'.split(),stdin=subprocess.PIPE)
    for i in range(a,b): p.stdin.write(frame(i/F).tobytes())
    p.stdin.close(); sys.exit(p.wait())
