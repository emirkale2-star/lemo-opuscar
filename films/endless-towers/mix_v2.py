"""The world's sound -> out/mix.wav. 15 s, no music. Real recordings only (CREDITS)."""
import os,sys,numpy as np,soundfile as sf
from scipy.signal import resample_poly
LIB=os.environ.get('LIB') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')); sys.path.insert(0,LIB)
from core.audio import sampler as S
from core.audio.sfx import SR,lp,hp,limit
DUR=15.0; N=int(DUR*SR)
def rec(f,sec):
  x,sr=sf.read('sfx/'+f); x=x if x.ndim==1 else x.mean(1); x=np.trim_zeros(x); x=resample_poly(x,SR,sr); n=int(sec*SR); k=int(.9*SR)
  if len(x)<n:   # long crossfaded loop
    o=np.zeros(n+len(x)); w=np.ones(len(x)); w[:k]=np.sin(np.linspace(0,np.pi/2,k)); w[-k:]=np.cos(np.linspace(0,np.pi/2,k)); i=0
    while i<n: o[i:i+len(x)]+=x*w; i+=len(x)-k
    x=o
  return x[:n]
st=lambda a,b:np.stack([a,b],1); rms=lambda x:np.sqrt((x**2).mean()); env=lambda P:np.interp(np.arange(N)/SR,*zip(*P))[:,None]
W='w3-117504-'
sea=rec('5-208810-A.wav',15.2); sea=st(sea[:N],np.roll(sea,SR*2)[:N]); sea/=rms(sea)
wind=st(rec(W+'A.wav',15)[:N],rec(W+'B.wav',15)[:N]); wind/=rms(wind)
b=rec('4-187769-A.wav',15)[:N]; bird=st(b*.8,b); bird/=rms(bird)
bell=np.zeros(N); x=rec('5-219044-A.wav',5)[int(1.44*SR):]; x=lp(x,2600); x/=np.abs(x).max(); k=np.linspace(1,0,len(x))**.8; bell[int(6.6*SR):int(6.6*SR)+len(x)]+=x*k; bell=S.room(st(bell*.8,bell),size=.9,mix=.5); bell=np.asarray(bell)[:N]; bell=np.pad(bell,((0,N-len(bell)),(0,0)))
db=lambda v:10**(v/20)
mix=sea*db(-27)*env([(0,1),(5,.9),(10,.7),(15,.7)])+wind*db(-30)*env([(0,.7),(5,.8),(9,1.1),(15,.9)])+bird*db(-31)*env([(0,1),(5,.75),(8.5,.12),(10,0),(15,0)])+bell*db(-4)
f=np.ones(N); f[-int(.8*SR):]=np.linspace(1,0,int(.8*SR))**1.3; f[:int(.3*SR)]=np.linspace(0,1,int(.3*SR)); mix=mix*f[:,None]
print('peak',np.abs(mix).max()); sf.write('out/mix.wav',np.clip(mix,-.95,.95),SR)
dB=lambda x,a,b:20*np.log10(rms(x[int(a*SR):int(b*SR)])+1e-9)
for a,b in [(0,3),(3,6),(6.4,8),(8,11),(11,14)]: print(a,b,'mix %.1f sea %.1f'%(dB(mix,a,b),dB(sea*db(-27),a,b)))
