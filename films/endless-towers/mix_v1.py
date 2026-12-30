"""Music and world -> out/mix.wav. 15 s, D major. Sampled instruments and real recordings only (CREDITS)."""
import os,sys,numpy as np,soundfile as sf
from scipy.signal import resample_poly
LIB=os.environ.get('LIB') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')); sys.path.insert(0,LIB)
from core.audio import sampler as S
from core.audio.sfx import SR,lp,hp,limit
S.seed(3); DUR=15.0; N=int(DUR*SR); M=[]
def p(t,i,n,d,v,pan=0,**k): M.append(dict(t=t,inst=i,pitch=n,dur=d,vel=v,pan=pan,**k))
def pad(t,d,notes,at=1.1,rel=1.6):
  for i,n,q,pan in notes: p(t,i,n,d,q,pan,attack=at,release=rel)
pad(0,3.4,[('cellos','D3',.30,-.2),('cellos','A3',.22,.15)],at=.8)
pad(3,3.3,[('contrabass','B1',.26,0),('cellos','B2',.34,-.2),('cellos','F#3',.30,.15),('violas','D4',.26,.25)])
pad(6,3.3,[('contrabass','G1',.32,0),('cellos','G2',.40,-.2),('cellos','D3',.34,.15),('violas','B3',.32,.25),('violins','D4',.24,-.3),('horn','G2',.20,.1)])
pad(9,2.3,[('contrabass','A1',.34,0),('cellos','A2',.42,-.2),('cellos','E3',.36,.15),('violas','A3',.32,.25),('violins','E4',.28,-.3),('horn','A2',.22,.1)],at=.8,rel=1.2)
pad(11,3.4,[('contrabass','D2',.38,0),('cellos','D3',.46,-.2),('cellos','A3',.40,.15),('violas','F#4',.36,.25),('violins','A4',.32,-.3),('violins','D5',.22,-.35),('horn','D3',.26,.1)],at=.7,rel=1.3)
for t,n,v in [(1,'D4',.28),(2,'A4',.26),(3,'F#4',.32),(4,'B4',.30),(5,'D5',.30),(6,'B4',.34),(6.5,'D5',.30),(7,'G4',.32),(7.5,'B4',.30),(8,'D5',.32),(8.5,'G5',.32),(9,'E5',.34),(9.5,'A4',.30),(10,'C#5',.34),(10.5,'E5',.34),(11,'F#5',.40),(11.5,'D5',.32),(12,'A5',.34),(13,'D5',.30)]: p(t,'harp',n,3,v,-.25)
p(11,'hand_chimes','D5',3.4,.28,.3); p(12.5,'hand_chimes','A5',2.4,.20,.3)
sco=S.render(M,DUR); sco=np.asarray(sco,dtype=float); sco=sco.T if sco.shape[0]==2 and sco.ndim==2 else sco
sco=S.room(sco,size=.8,mix=.34); sco=np.asarray(sco)[:N]; sco=np.pad(sco,((0,N-len(sco)),(0,0)))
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
db=lambda v:10**(v/20); sco=sco/rms(sco)*db(-20)
mix=sco*env([(0,.9),(15,1)])+sea*db(-36)*env([(0,1),(5,.8),(15,.55)])+wind*db(-38)*env([(0,.8),(8,1),(15,.8)])+bird*db(-41)*env([(0,1),(5,.7),(8,0),(15,0)])+bell*db(-10)
f=np.ones(N); f[-int(.8*SR):]=np.linspace(1,0,int(.8*SR))**1.3; f[:int(.15*SR)]=np.linspace(0,1,int(.15*SR)); mix=mix*f[:,None]
mix=mix/max(1e-9,np.abs(mix).max())*.8; sf.write('out/mix.wav',mix,SR)
ms=lambda x,a,b:20*np.log10(rms(x[int(a*SR):int(b*SR)])+1e-9)
for a,b in [(0,3),(3,6),(6,9),(9,11),(11,14)]: print(a,b,'mix %.1f score %.1f bell %.1f'%(ms(mix,a,b),ms(sco,a,b),ms(bell*db(-10),a,b)))
print('\n'.join(S.credits(sorted({m['inst'] for m in M}))),file=open('out/instrument_credits.txt','w'))
