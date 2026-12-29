"""Score + world -> out/mix60.wav. 60 BPM, 60 s, D minor to D major. Sampled instruments only; wind and fire are real recordings (sfx/, CREDITS)."""
import os,sys,re,numpy as np,soundfile as sf
from scipy.signal import resample_poly
LIB=os.environ.get('LIB') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')); sys.path.insert(0,LIB)
from core.audio import sampler as S
from core.audio.sfx import SR,lp,hp,limit
src=open('film60.py').read(); ns={}
exec(src.split("if __name__=='__main__'")[0],ns); WT,WIN=ns['WT'],ns['WIN']
S.seed(4); DUR=60.0; N=int(DUR*SR); M=[]
def p(t,i,n,d,v,pan=0,**k): M.append(dict(t=t,inst=i,pitch=n,dur=d,vel=v,pan=pan,**k))
long=dict(attack=1.1,release=1.6)
def pad(t,d,notes,v=1.,at=1.1,rel=1.6):
  for i,n,q,pan in notes: p(t,i,n,d,q*v,pan,attack=at,release=rel)
def harp(L,v=.34,pan=-.25):
  for t,n in L: p(t,'harp',n,3.2,v,pan)
# lake: a bare fifth on D, a slow harp figure
pad(0,8.4,[('contrabass','D2',.26,0),('cellos','D3',.30,-.2),('cellos','A3',.24,.15)]); pad(4,4.4,[('violas','F4',.20,.25)])
harp([(1.5,'D4'),(2.5,'A4'),(3.5,'F4'),(4,'E4'),(5.5,'D5'),(6.5,'C5'),(7.25,'A4')])
pad(8,5.3,[('contrabass','Bb1',.26,0),('cellos','Bb2',.30,-.2),('cellos','F3',.26,.15),('violas','D4',.24,.25)])
harp([(8,'Bb3'),(9,'F4'),(10,'D4'),(10.5,'E4'),(11.5,'F4')],.30); p(9,'hand_chimes','D5',3.5,.20,.3)
# bridge and gate: wider, a low horn, a walking harp
pad(13,4.3,[('contrabass','D2',.32,0),('cellos','D3',.36,-.2),('cellos','A3',.30,.15),('violas','F4',.26,.25),('horn','D3',.20,.1)])
pad(17,4.3,[('contrabass','G1',.32,0),('cellos','G2',.36,-.2),('cellos','D3',.30,.15),('violas','Bb3',.28,.25),('violins','D4',.20,-.3),('horn','G2',.20,.1)])
harp([(13+k,n) for k,n in enumerate(['D3','A3','D4','F4','G3','D4','G4','Bb4'])],.36)
pad(21,5.2,[('contrabass','A1',.30,0),('cellos','A2',.34,-.2),('cellos','E3',.28,.15),('violas','A3',.22,.25)],at=.8,rel=2.0)
harp([(21,'A3'),(22,'E4'),(23,'A4'),(24.5,'E4')],.28)
# the hall: almost nothing, held breath
pad(26.3,6,[('cellos','D3',.20,-.2),('violas','A3',.18,.2)],at=2.0); p(27,'hand_chimes','A5',4,.20,.3); p(29,'hand_chimes','F5',4,.18,.3); harp([(30,'D4'),(31,'E4')],.24)
pad(32,3.1,[('cellos','Bb2',.24,-.2),('violas','F3',.22,.2)]); harp([(33,'D4'),(34,'F4')],.24)
# the fire catches (35)
pad(34.95,3.3,[('contrabass','G1',.34,0),('cellos','G2',.42,-.2),('cellos','D3',.38,.1),('violas','Bb3',.36,.25),('violins','D4',.28,-.3),('horn','G3',.22,.1)],at=.5,rel=1.4)
harp([(35+k*.125,n) for k,n in enumerate(['G3','D4','G4','Bb4','D5','G5'])],.38); harp([(36.5,'D5'),(37.5,'Bb4')],.32)
pad(38,3.3,[('contrabass','C2',.32,0),('cellos','C3',.38,-.2),('cellos','G3',.34,.1),('violas','E4',.32,.25),('violins','G4',.26,-.3)],at=.7,rel=1.3); harp([(38,'C4'),(39,'G4'),(40,'E5')],.34)
pad(41,3.2,[('contrabass','A1',.32,0),('cellos','A2',.38,-.2),('cellos','E3',.34,.1),('violas','C#4',.32,.25),('violins','E4',.26,-.3)],at=.7,rel=1.2); harp([(41,'A3'),(42,'E4'),(43,'C#5')],.34)
# the castle wakes (44): D major, a rising harp tied to the windows
pad(44,4.3,[('contrabass','D2',.36,0),('cellos','D3',.44,-.2),('cellos','A3',.38,.1),('violas','F#4',.36,.25),('violins','A4',.28,-.3),('horn','D3',.24,.1)],at=.8)
pad(48,4.3,[('contrabass','G1',.36,0),('cellos','G2',.42,-.2),('cellos','D3',.38,.1),('violas','B3',.36,.25),('violins','D5',.30,-.3),('horn','G3',.22,.1)],at=.8)
sc=['D4','F#4','A4','B4','D5','E5','F#5','A5','B5','D6','E6','F#6','A6']; seen=[]
for t in sorted(WT.values()):
  g=round(t/.25)*.25
  if g not in seen: seen.append(g); p(g,'harp',sc[min(len(seen)-1,12)] if len(seen)<14 else ['B5','D6','F#6','D6'][len(seen)%4],2.6,max(.20,.38-.012*len(seen)),-.2+.025*len(seen))
# the lake again, everything lit: the opening figure, now in the major
pad(52,7.0,[('contrabass','D2',.34,0),('cellos','D3',.42,-.2),('cellos','A3',.36,.1),('violas','F#4',.32,.25),('violins','A4',.26,-.3)],at=.9,rel=1.8); pad(54,5,[('violins','D5',.22,-.3)])
harp([(52,'D4'),(53,'A4'),(54,'F#4'),(54.5,'E4'),(55.5,'D5'),(56.5,'F#5'),(57.5,'A5')],.34); p(54,'hand_chimes','D5',4,.26,.3); p(57.5,'hand_chimes','A5',3,.20,.3)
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
wind=np.stack([lp(loop(db(wa,-20),N),2600),lp(loop(db(wb,-20),N,off=SR),2600)],1)*env([(0,0),(1.5,.8),(5,1),(12.9,.85),(13.3,1),(20,1),(25,.9),(26,.25),(43.8,.2),(44.1,.75),(50,.6),(58,.55),(60,0)])
fr=load('4-182368-A.wav',170); fr2=np.roll(fr,int(1.7*SR))
fire=np.stack([loop(fr,N,.4),loop(fr2,N,.4)],1); fire=db(fire,-20)
fire=np.tanh(fire*1.3)*env([(0,0),(26.5,0),(29.5,.14),(31.9,.2),(32.1,.30),(34.85,.32),(35.25,1.),(40.9,.75),(41.1,1.),(43.9,.9),(44.1,0),(60,0)])
ms=lambda x,a,b:20*np.log10(np.sqrt(np.mean(x[int(a*SR):int(b*SR)]**2))+1e-9)
sco=sco*10**((-20-ms(sco,0,60))/20); G=dict(score=1.,wind=.34,fire=.50)
mix=sco*G['score']+wind*G['wind']+fire*G['fire']; e=np.ones(N); k=int(1.4*SR); e[-k:]=np.cos(np.linspace(0,np.pi/2,k))**1.3; mix*=e[:,None]
for c in (0,1): mix[:,c]=limit(mix[:,c],.9)
os.makedirs('out',exist_ok=True); sf.write('out/mix60.wav',mix.astype('float32'),SR,subtype='FLOAT')
print('peak',abs(mix).max())
for a,b in [(0,4),(4,8),(8,13),(13,21),(21,26),(26,32),(32,34.9),(35,41),(41,44),(44,52),(52,58)]: print(a,b,'score %.1f wind %.1f fire %.1f'%(ms(sco,a,b),ms(wind*G['wind'],a,b),ms(fire*G['fire'],a,b)))
print('\n'.join(S.credits(sorted({m['inst'] for m in M}))),file=open('out/instrument_credits.txt','w'))
