"""Cut the painting into layers -> plates/layers.npz (hill matte, boats, water, clouds, windows). Coordinates are in 720x1280 painting pixels."""
import cv2,numpy as np
im=cv2.imread('samples/1-endless-towers.png'); H,W=im.shape[:2]
def poly(p,v=255): m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array(p,np.int32)],v); return m
# hill: sure inside / sure outside, the edge found by grabCut
inside=poly([(0,900),(60,925),(122,945),(134,870),(170,870),(176,1000),(188,962),(208,962),(220,1000),(300,975),(400,1010),(470,1010),(560,1060),(640,1090),(720,1120),(720,1280),(0,1280)])
outer=poly([(0,755),(70,775),(70,850),(110,870),(130,832),(150,830),(175,845),(200,865),(250,885),(330,885),(350,935),(440,940),(455,905),(475,905),(490,960),(540,990),(625,1010),(640,1010),(720,1050),(720,1280),(0,1280)])
g=np.full((H,W),cv2.GC_BGD,np.uint8); g[outer>0]=cv2.GC_PR_BGD; lum=im.mean(2); g[(outer>0)&(lum<52)]=cv2.GC_PR_FGD; g[inside>0]=cv2.GC_FGD
cv2.grabCut(im,g,None,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_MASK)
m=((g==1)|(g==3)).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(m); m=(l==1+np.argmax(st[1:,4])).astype(np.uint8)
n,l,st,_=cv2.connectedComponentsWithStats(1-m)
for i in range(1,n):
  if st[i,4]<400: m[l==i]=1
# guided filter on the big plate for a fine edge
big=cv2.imread('plates/towers4x.png').astype(np.float32)/255; h2=cv2.resize(big,(W*2,H*2),interpolation=cv2.INTER_AREA); I=h2.mean(2); P=cv2.resize(m.astype(np.float32),(W*2,H*2),interpolation=cv2.INTER_LINEAR)
bf=lambda a:cv2.boxFilter(a,-1,(9,9)); mi,mp=bf(I),bf(P); a=(bf(I*P)-mi*mp)/(bf(I*I)-mi*mi+4e-4); b=mp-a*mi; hill=np.clip((bf(a)*I+bf(b)-.12)/.76,0,1)
band=cv2.dilate(m,np.ones((7,7)))-cv2.erode(m,np.ones((7,7))); band=cv2.resize(band,(W*2,H*2),interpolation=cv2.INTER_NEAREST); hill=np.where(band>0,hill,P)
# water, sky, clouds
hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); B,G,R=[im[...,i].astype(np.float32) for i in range(3)]
wat=((B>R+14)&(hsv[...,1]>60)).astype(np.uint8); wat[:508]=0; wat[960:]=0; wat[m>0]=0
wat=cv2.morphologyEx(wat,cv2.MORPH_OPEN,np.ones((3,3))); n,l,st,_=cv2.connectedComponentsWithStats(wat)
for i in range(1,n):
  if st[i,4]<250: wat[l==i]=0
wat=cv2.morphologyEx(wat,cv2.MORPH_CLOSE,np.ones((5,5)))
cl=((lum>168)&(hsv[...,1]<62)).astype(np.float32); cl*=cv2.GaussianBlur(np.maximum.reduce([poly(p) for p in [[(478,300),(560,260),(720,226),(720,342),(560,342),(480,325)],[(445,390),(550,350),(556,470),(500,470),(445,410)],[(335,430),(405,405),(405,452),(340,450)],[(0,425),(75,430),(75,475),(0,480)]]]),(0,0),3)/255.
cl=cv2.GaussianBlur(cl,(0,0),2.2)
np.savez_compressed('plates/layers.npz',hill=(hill*255).astype(np.uint8),water=wat*255,cloud=(np.clip(cl*1.3,0,1)*255).astype(np.uint8))
o=im.copy(); o[m>0]=o[m>0]*.4+np.array([60,60,255])*.6; o[wat>0]=o[wat>0]*.5+np.array([255,255,0])*.5; o=(o*(1-cl[...,None]*.8)+np.array([255,0,255])*cl[...,None]*.8).astype(np.uint8)
hh=cv2.resize((np.array([.2,.75,.2])*(1-hill[...,None])+cv2.resize(big,(W*2,H*2))*hill[...,None])[1500:2150,0:1440],(1080,488)); cv2.imwrite('stills/masks.jpg',o); cv2.imwrite('stills/hill.jpg',(hh*255).astype(np.uint8))
