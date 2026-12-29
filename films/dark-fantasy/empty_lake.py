# lake without the traveller: turn the lantern's orange back into ice, then cover the figure with neighbouring ice
from PIL import Image; import numpy as np; from scipy.ndimage import gaussian_filter
im=Image.open('plates/lake4x.png').convert('RGB'); X0,Y0,X1,Y1=150,980,460,1210
a=np.asarray(im.crop((X0*4,Y0*4,X1*4,Y1*4))).astype('f4')/255; o=a.copy()
yy,xx=np.mgrid[0:a.shape[0],0:a.shape[1]]; x=X0+xx/4; y=Y0+yy/4
l=a@np.array([.35,.45,.2]); w=gaussian_filter(np.clip((a[...,0]-a[...,2]-.045)*8,0,1),5)*np.clip((y-1070)/14,0,1)*np.clip((1-(((x-300)/105)**4+((y-1112)/62)**4))*3,0,1)
ice=(np.where(l<.16,l,.16+.22*(l-.16)))[...,None]*np.array([1.0,1.0,1.12]); o=o*(1-w[...,None])+ice*w[...,None]
def patch(cx,cy,rx,ry,dx,dy,f):
  global o
  m=np.clip((1-(np.abs((x-cx)/rx)**3+np.abs((y-cy)/ry)**3))*2.5,0,1); m=gaussian_filter(m,f)[...,None]; src=np.roll(o,(-int(dy*4),-int(dx*4)),(0,1))
  lo=lambda q:np.stack([gaussian_filter(q[...,c],(8,70)) for c in range(3)],-1)
  L=lo(o); xl,xr=int((cx-rx*1.35-X0)*4),int((cx+rx*1.35-X0)*4); k=np.clip((xx-xl)/(xr-xl),0,1)[...,None]; base=L[:,xl:xl+1]*(1-k)+L[:,xr:xr+1]*k   # brightness of clean ice on both sides
  o=o*(1-m)+np.clip(src-lo(src)+base,0,1)*m
patch(292,1046,42,46,80,0,14); patch(284,1095,22,24,-36,-3,7)
im.paste(Image.fromarray((np.clip(o,0,1)*255).astype('uint8')),(X0*4,Y0*4)); im.save('plates/lake_empty4x.png',compress_level=1)
