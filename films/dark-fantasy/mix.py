"""Score + world -> out/mix.wav. 60 BPM, D minor to D major. Sampled instruments only; wind and fire are real recordings (sfx/, CREDITS)."""
import os,sys,re,numpy as np,soundfile as sf
from scipy.signal import resample_poly
LIB=os.environ.get('LIB') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')); sys.path.insert(0,LIB)
from core.audio import sampler as S
from core.audio.sfx import SR,lp,hp,limit
src=open('film.py').read(); ns={}
exec(src.split("if __name__=='__main__'")[0],ns); WT,WIN=ns['WT'],ns['WIN']
S.seed(4); DUR=20.0; N=int(DUR*SR); M=[]
def p(t,i,n,d,v,pan=0,**k): M.append(dict(t=t,inst=i,pitch=n,dur=d,vel=v,pan=pan,**k))
long=dict(attack=1.1,release=1.6)
# A: a bare fifth on D, a slow harp figure
p(0,'cellos','D3',7.2,.30,-.2,**long); p(.4,'cellos','A3',6.8,.24,.15,**long); p(0,'contrabass','D2',7.2,.26,0,**long)
p(3.6,'violas','F4',3.6,.20,.25,**long)
for t,n,v in [(1,'D4',.36),(2,'A4',.34),(3,'F4',.32),(3.5,'E4',.28),(4.5,'D5',.36),(5.5,'C5',.30),(6.25,'A4',.28)]: p(t,'harp',n,3,v,-.25)
# B: held breath on Bb, then the fire catches (9.5): the harmony opens
p(6.9,'cellos','Bb2',2.9,.28,-.2,**long); p(7.0,'violas','F3',2.8,.22,.2,**long)
p(8.0,'harp','D4',2,.26,-.25)
for n,i,v,pan in [('G2','contrabass',.30,0),('G2','cellos',.38,-.2),('D3','cellos',.36,.1),('Bb3','violas',.34,.25),('D4','violins',.24,-.3)]: p(9.45,i,n,2.5,v,pan,attack=.5,release=1.4)
for k,n in enumerate(['G3','D4','G4','Bb4','D5','G5']): p(9.5+k*.125,'harp',n,3,.40-.015*k,-.25)
for n,i,v,pan in [('A2','contrabass',.28,0),('A2','cellos',.36,-.2),('E3','cellos',.34,.1),('C#4','violas',.30,.25),('E4','violins',.24,-.3)]: p(11.8,i,n,2.4,v,pan,attack=.7,release=1.3)
for t,n in [(11.75,'E4'),(12.5,'A4'),(13.25,'C#5')]: p(t,'harp',n,3,.34,-.25)
# C: D major; each step of the wake is a rising harp / hand chime, tied to the windows
for n,i,v,pan in [('D2','contrabass',.34,0),('D3','cellos',.42,-.2),('A3','cellos',.36,.1),('F#4','violas',.34,.25),('A4','violins',.28,-.3)]: p(14.0,i,n,5.2,v,pan,attack=.8,release=1.2)
p(16.2,'violins','D5',3.0,.24,-.3,attack=1.0,release=1.3)
sc=['D4','F#4','A4','B4','D5','E5','F#5','A5','B5','D6','E6','F#6','A6']; ts=sorted(WT.values()); q=.25; seen=[]
for t in ts:
  g=round(t/q)*q
  if g not in seen: seen.append(g); p(g,'harp',sc[min(len(seen)-1,12)],2.5,.38-.012*len(seen),-.2+.03*len(seen))
for t,n,v in [(14.5,'D5',.34),(16,'A5',.28),(17.5,'F#5',.28),(18.25,'D5',.24)]: p(t,'hand_chimes',n,3,v,.3)
sco=S.render(M,dur=DUR+1); sco=S.room(sco,size=.8,mix=.34)[:N]
tt=np.arange(N)/SR
env=lambda P:np.interp(tt,*zip(*P))[:,None]
def load(f,hpf):
  x,sr=sf.read('sfx/'+f); x=x if x.ndim==1 else x.mean(1); x=x[:int(4.95*sr)]; x=hp(resample_poly(x,SR//300,sr//300),hpf); return x
def loop(x,n,xf=1.2,off=0):
  f=int(xf*SR); w=np.sin(np.linspace(0,np.pi/2,f)); o=np.zeros(n+2*len(x)); i=0
  while i<n+off: s=x.copy(); s[:f]*=w; s[-f:]*=w[::-1]; o[i:i+len(s)]+=s[:max(0,len(o)-i)]; i+=len(s)-f
  return o[off:off+n]
db=lambda x,d:x*10**(d/20)/np.sqrt(np.mean(x**2))
wa,wb=load('w3-117504-A.wav',90),load('w3-117504-B.wav',90)
wind=np.stack([lp(loop(db(wa,-20),N),2600),lp(loop(db(wb,-20),N,off=SR),2600)],1)*env([(0,.0),(1.0,.8),(4,1),(6.85,.8),(7.1,.22),(13.8,.22),(14.05,.75),(17,.6),(19,.5),(20,0)])
fr=load('4-182368-A.wav',170); fr2=np.roll(fr,int(1.7*SR))
fire=np.stack([loop(fr,N,.4),loop(fr2,N,.4)],1); fire=db(fire,-20)
fire=np.tanh(fire*1.3)*env([(0,0),(6.98,0),(7.1,.28),(9.35,.30),(9.75,1.0),(13.9,.85),(14.05,.0),(20,0)])
ms=lambda x,a,b:20*np.log10(np.sqrt(np.mean(x[int(a*SR):int(b*SR)]**2))+1e-9)
sco=sco*10**((-20-ms(sco,0,20))/20); G=dict(score=1.,wind=.34,fire=.50)
mix=sco*G['score']+wind*G['wind']+fire*G['fire']; e=np.ones(N); k=int(1.0*SR); e[-k:]=np.cos(np.linspace(0,np.pi/2,k))**1.3; mix*=e[:,None]
for c in (0,1): mix[:,c]=limit(mix[:,c],.9)
os.makedirs('out',exist_ok=True); sf.write('out/mix.wav',mix.astype('float32'),SR,subtype='FLOAT')
print('peak',abs(mix).max())
for a,b in [(0,2),(2,4.5),(4.5,7),(7,9.4),(9.5,12),(12,14),(14,16),(16,18),(18,19.5)]: print(a,b,'score %.1f wind %.1f fire %.1f'%(ms(sco,a,b),ms(wind*G['wind'],a,b),ms(fire*G['fire'],a,b)))
print('\n'.join(S.credits(sorted({m['inst'] for m in M}))),file=open('out/instrument_credits.txt','w'))
