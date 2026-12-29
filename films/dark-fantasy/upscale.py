# Real-ESRGAN (realesr-general-x4v3, BSD-3) run through onnxruntime, weights read without torch
import zipfile,pickle,sys,numpy as np,onnx,onnxruntime as ort,time
from onnx import helper as h,numpy_helper as nh,TensorProto as T
from PIL import Image
z=zipfile.ZipFile(sys.argv[1]);root=[n for n in z.namelist() if n.endswith('data.pkl')][0][:-8]
class U(pickle.Unpickler):
  def find_class(s,m,n):
    if n=='_rebuild_tensor_v2': return lambda st,off,size,stride,*r:(st[off:off+int(np.prod(size))].reshape(size)).copy()
    if n=='OrderedDict':
      import collections;return collections.OrderedDict
    if m=='torch' and n.endswith('Storage'): return n
    raise pickle.UnpicklingError(m+'.'+n)
  def persistent_load(s,p):
    return np.frombuffer(z.read(root+'data/'+p[2]),{'FloatStorage':np.float32,'HalfStorage':np.float16}[p[1]]).astype(np.float32)
sd=U(z.open(root+'data.pkl')).load();sd=sd.get('params_ema',sd.get('params',sd))
ids=sorted({int(k.split('.')[1]) for k in sd});nodes=[];ini=[];x='in'
for i in ids:
  w=sd[f'body.{i}.weight']
  if w.ndim==4:
    ini+=[nh.from_array(w,f'w{i}'),nh.from_array(sd[f'body.{i}.bias'],f'b{i}')];nodes.append(h.make_node('Conv',[x,f'w{i}',f'b{i}'],[f'o{i}'],pads=[1]*4,kernel_shape=[3,3]))
  else:
    ini.append(nh.from_array(w.reshape(-1,1,1),f'w{i}'));nodes.append(h.make_node('PRelu',[x,f'w{i}'],[f'o{i}']))
  x=f'o{i}'
nodes.append(h.make_node('DepthToSpace',[x],['d'],blocksize=4,mode='CRD'))
ini.append(nh.from_array(np.array([1,1,4,4],np.float32),'sc'));nodes.append(h.make_node('Resize',['in','','sc'],['r'],mode='nearest',coordinate_transformation_mode='asymmetric',nearest_mode='floor'));nodes.append(h.make_node('Add',['d','r'],['out']))
g=h.make_graph(nodes,'g',[h.make_tensor_value_info('in',T.FLOAT,[1,3,None,None])],[h.make_tensor_value_info('out',T.FLOAT,None)],ini)
m=h.make_model(g,opset_imports=[h.make_opsetid('',13)]);m.ir_version=8
s=ort.InferenceSession(m.SerializeToString(),providers=['CPUExecutionProvider'])
for a,b in zip(sys.argv[2::2],sys.argv[3::2]):
  t=time.time();im=np.asarray(Image.open(a).convert('RGB')).astype(np.float32)/255;H,W=im.shape[:2];out=np.zeros((H*4,W*4,3),np.float32);q=272
  for y in range(0,H,q):
    y0,y1=max(0,y-16),min(H,y+q+16);r=s.run(None,{'in':im[y0:y1].transpose(2,0,1)[None]})[0][0].transpose(1,2,0);e=min(H,y+q);out[y*4:e*4]=r[(y-y0)*4:(e-y0)*4]
  Image.fromarray((np.clip(out,0,1)*255).astype('uint8')).save(b,compress_level=1);print(b,W,H,'%.0fs'%(time.time()-t),flush=True)
