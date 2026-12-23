"""CUDA driver backend for the wide NCA. PTX generated locally, no toolkit needed.
Inputs, states and derivatives are stored plane-major for coalesced stencil reads.
Each block is a multiple of 64, so grid rows never straddle two training cases.
"""
import ctypes as ct
import struct
import numpy as np

U=ct.c_uint64
I=ct.c_int
ptr=ct.byref
cuda=ct.WinDLL('nvcuda.dll')

def call(name,*args):
    code=getattr(cuda,name)(*args)
    if code:
        msg=ct.c_char_p()
        cuda.cuGetErrorString(code,ptr(msg))
        raise RuntimeError((name,code,msg.value))

def literal(x):
    return '0f'+struct.pack('>f',x).hex()

# Plane indices: input and activity, static features, pre-activation,
# recurrent states, eight sets of dynamic features, tanh activations,
# pre-activation gradients, ping-pong state gradients, loss and count.
X,D,Y,A,S,P,R,F,H,G,B,L,C=0,1,2,3,4,14,22,24,56,120,184,192,193

def program(n):
    lines=['.version 7.5','.target sm_80','.address_size 64']
    def emit(s):
        lines.append(s+';')
    def start(name):
        lines.append(f'.visible .entry {name}(.param .u64 mem,.param .u64 weights,.param .u64 output) {{')
        lines.append('.reg .b32 i,t,ix,iy,lane; .reg .b64 a,b,w,o,offset; .reg .pred p; .reg .f32 f<256>;')
        emit('ld.param.u64 a,[mem]');emit('ld.param.u64 w,[weights]');emit('ld.param.u64 o,[output]')
        emit('mov.u32 i,%ctaid.x');emit('mov.u32 t,%tid.x');emit('mad.lo.u32 i,i,128,t')
        emit('and.b32 ix,i,63');emit('shr.u32 iy,i,6');emit('and.b32 iy,iy,63')
        emit('and.b32 lane,i,31');emit('mul.wide.u32 offset,i,4');emit('add.u64 a,a,offset')
    def end():
        lines.append('ret; }')
    def read(r,k,delta=0):
        emit(f'ld.global.f32 f{r},[a+{(k*n+delta)*4}]')
    def store(k,r):
        emit(f'st.global.f32 [a+{4*k*n}],f{r}')
    def weight(r,k):
        emit(f'ld.global.f32 f{r},[w+{4*k}]')
    def lap(r,k,h,scale=1):
        # Load invalid neighbours from the allocated adjacent planes, then
        # zero their contribution to implement the CPU no-flux boundary.
        read(240,k)
        for j,(delta,coord,op,limit) in enumerate([(-h,'ix','ge',h),(h,'ix','lt',64-h),(-64*h,'iy','ge',h),(64*h,'iy','lt',64-h)]):
            read(241+j,k,delta)
            emit(f'setp.{op}.u32 p,{coord},{limit}')
            emit(f'sub.f32 f{241+j},f{241+j},f240')
            emit(f'selp.f32 f{241+j},f{241+j},0f00000000,p')
        emit('add.f32 f241,f241,f242');emit('add.f32 f243,f243,f244')
        emit('add.f32 f241,f241,f243')
        emit(f'mul.f32 f{r},f241,{literal(scale*.25)}')
    def dot(dest,first,count,neuron,shift):
        for k in range(count):
            weight(230,(k+shift)*8+neuron)
            emit(f'fma.rn.f32 f{dest},f{first+k},f230,f{dest}')
    start('init')
    read(0,D)
    emit('setp.gt.f32 p,f0,0f00000000');emit('selp.f32 f1,0f3f800000,0f00000000,p')
    store(A,1)
    emit('mov.f32 f2,0f00000000')
    store(R,2)
    end()
    start('static_features')
    lap(0,X,1,20)
    read(1,X);emit(f'sub.f32 f1,f1,{literal(.3)}');emit('add.f32 f1,f1,f1')
    read(2,D);emit(f'mul.f32 f2,f2,{literal(.125)}');emit(f'min.f32 f2,f2,{literal(2)}')
    lap(3,A,1);lap(4,D,1)
    emit('mov.f32 f5,0f3f800000')
    lap(6,X,2,20);lap(7,X,4,20);lap(8,A,2);lap(9,A,4)
    for k in range(10):store(S+k,k)
    for j in range(8):
        emit('mov.f32 f10,0f00000000')
        dot(10,0,10,j,4)
        store(P+j,10)
    end()
    for step in range(8):
        start(f'forward{step}')
        state=R+step%2
        read(0,state)
        for k,h in enumerate((1,2,4),1):lap(k,state,h)
        for k in range(4):store(F+4*step+k,k)
        emit('mov.f32 f11,0f00000000')
        for j in range(8):
            read(10,P+j)
            dot(10,0,4,j,0)
            emit('tanh.approx.f32 f10,f10')
            store(H+8*step+j,10)
            weight(12,112+j)
            emit('fma.rn.f32 f11,f10,f12,f11')
        read(13,A)
        emit(f'mul.f32 f11,f11,{literal(.25)}')
        emit('fma.rn.f32 f11,f11,f13,f0')
        store(R+1-step%2,11)
        if step==7:
            read(14,X);read(15,Y)
            emit('setp.num.f32 p,f15,f15')
            emit(f'fma.rn.f32 f14,f11,{literal(.05)},f14')
            emit('sub.f32 f14,f14,f15')
            emit('selp.f32 f14,f14,0f00000000,p')
            emit(f'mul.f32 f14,f14,{literal(20)}')
            emit(f'fma.rn.f32 f16,f14,f14,{literal(.0004)}')
            emit('sqrt.rn.f32 f16,f16')
            emit('div.rn.f32 f17,f14,f16')
            store(B,17)
            emit(f'sub.f32 f16,f16,{literal(.02)}')
            store(L,16)
            emit('selp.f32 f18,0f3f800000,0f00000000,p')
            store(C,18)
        end()
    for step in range(7,-1,-1):
        start(f'back{step}')
        prev=B+4*((7-step)%2)
        dest=B+4*(step%2)
        read(0,prev)
        if step<7:
            for k,h in enumerate((1,2,4),1):
                lap(1,prev+k,h)
                emit('add.f32 f0,f0,f1')
        read(1,A)
        emit('mul.f32 f1,f1,f0')
        emit(f'mul.f32 f1,f1,{literal(.25)}')
        # The scalar update derivative is needed for the output weights.
        store(194+step,1)
        for k in range(1,4):emit(f'mov.f32 f{k+1},0f00000000')
        for j in range(8):
            read(5,H+8*step+j)
            weight(6,112+j)
            emit('neg.f32 f7,f5')
            emit('fma.rn.f32 f7,f7,f5,0f3f800000')
            emit('mul.f32 f7,f7,f1')
            emit('mul.f32 f7,f7,f6')
            store(G+8*step+j,7)
            if step:
                for k,r in enumerate([0,2,3,4]):
                    weight(8,8*k+j)
                    emit(f'fma.rn.f32 f{r},f7,f8,f{r}')
        if step:
            for k,r in enumerate([0,2,3,4]):store(dest+k,r)
        end()
    start('reduce')
    # Thread-local sums across time, then across pixels within each warp.
    for j in range(48):emit(f'mov.f32 f{j},0f00000000')
    for step in range(8):
        for k in range(4):read(50+k,F+step*4+k)
        read(54,194+step)
        for j in range(8):
            read(55,G+step*8+j);read(56,H+step*8+j)
            emit(f'add.f32 f{j+32},f{j+32},f55')
            emit(f'fma.rn.f32 f{j+40},f54,f56,f{j+40}')
            for k in range(4):
                r=k*8+j
                emit(f'fma.rn.f32 f{r},f{50+k},f55,f{r}')
    emit('setp.eq.u32 p,lane,0')
    def reduce(r,k):
        for h in (16,8,4,2,1):
            emit(f'shfl.sync.bfly.b32 f60,f{r},{h},31,0xffffffff')
            emit(f'add.f32 f{r},f{r},f60')
        emit(f'@p red.global.add.f32 [o+{4*k}],f{r}')
    for j in range(32):reduce(j,j)
    for k in range(10):
        read(57,S+k)
        for j in range(8):
            emit(f'mul.f32 f58,f57,f{32+j}')
            reduce(58,32+8*k+j)
    for j in range(8):reduce(j+40,112+j)
    read(61,L);read(62,C);reduce(61,120);reduce(62,121)
    end()
    lines.append(f"""
.visible .entry gather(.param .u64 dest,.param .u64 source,.param .u64 ids) {{
.reg .b32 i,t,k,pos,idx,u,v;
.reg .b64 a,b,c,off,tmp;
ld.param.u64 a,[dest];
ld.param.u64 b,[source];
ld.param.u64 c,[ids];
mov.u32 i,%ctaid.x;
mov.u32 t,%tid.x;
mad.lo.u32 i,i,128,t;
shr.u32 k,i,12;
and.b32 pos,i,4095;
mul.wide.u32 off,k,4;
add.u64 c,c,off;
ld.global.u32 idx,[c];
mad.lo.u32 u,idx,12288,pos;
mul.wide.u32 off,u,4;
add.u64 b,b,off;
mul.wide.u32 tmp,i,4;
add.u64 a,a,tmp;
ld.global.u32 v,[b];
st.global.u32 [a],v;
ld.global.u32 v,[b+16384];
st.global.u32 [a+{4*n}],v;
ld.global.u32 v,[b+32768];
st.global.u32 [a+{8*n}],v;
ret;
}}""")
    return ('\n'.join(lines)+'\n').encode()

class Backend:
    def __init__(self,batch):
        self.batch=batch
        self.n=batch*4096
        call('cuInit',0)
        self.ctx=U()
        call('cuDevicePrimaryCtxRetain',ptr(self.ctx),0)
        call('cuCtxSetCurrent',self.ctx)
        self.mod=U()
        log=ct.create_string_buffer(8192)
        opts=(I*2)(5,6)
        args=(ct.c_void_p*2)(ct.addressof(log),8192)
        try:
            call('cuModuleLoadDataEx',ptr(self.mod),program(self.n),2,opts,args)
        except RuntimeError:
            print(log.value)
            raise
        self.ops=[]
        names=['init','static_features']+[f'forward{i}' for i in range(8)]+[f'back{i}' for i in reversed(range(8))]+['reduce']
        for name in names:
            fn=U()
            call('cuModuleGetFunction',ptr(fn),self.mod,name.encode())
            self.ops.append(fn)
        self.mem,self.weights,self.output=U(),U(),U()
        for buf,size in zip((self.mem,self.weights,self.output),(202*self.n,120,122)):
            call('cuMemAlloc_v2',ptr(buf),U(size*4))
        self.args=(ct.c_void_p*3)(*[ct.addressof(v) for v in (self.mem,self.weights,self.output)])

    def upload(self,folder,count):
        self.source,self.ids,self.gather=U(),U(),U()
        self.count=count
        call('cuModuleGetFunction',ptr(self.gather),self.mod,b'gather')
        call('cuMemAlloc_v2',ptr(self.source),U((count+1)*49152))
        call('cuMemAlloc_v2',ptr(self.ids),U(4*self.batch))
        for i in range(0,count,512):
            a=np.load(folder/f'{i:05}.npy')
            assert a.shape==(min(512,count-i),3,64,64) and a.dtype==np.float32
            call('cuMemcpyHtoD_v2',U(self.source.value+i*49152),U(a.ctypes.data),U(a.nbytes))
        dummy=np.zeros((3,64,64),dtype='f')
        dummy[2]=np.nan
        call('cuMemcpyHtoD_v2',U(self.source.value+count*49152),U(dummy.ctypes.data),U(49152))
        self.gargs=(ct.c_void_p*3)(*[ct.addressof(v) for v in (self.mem,self.source,self.ids)])

    def forward(self,x,params):
        if x.ndim==1:
            ids=np.full(self.batch,self.count,dtype=np.uint32)
            assert x.min()>=0 and x.max()<self.count
            ids[:len(x)]=x
            call('cuMemcpyHtoD_v2',self.ids,U(ids.ctypes.data),U(ids.nbytes))
            call('cuLaunchKernel',self.gather,self.n//128,1,1,128,1,1,0,None,self.gargs,None)
        else:
            self.copy_cases(x)
        w=np.concatenate([p.ravel() for p in params]).astype('f')
        assert w.size==120
        call('cuMemcpyHtoD_v2',self.weights,U(w.ctypes.data),U(w.nbytes))
        for op in self.ops[:10]:
            call('cuLaunchKernel',op,self.n//128,1,1,128,1,1,0,None,self.args,None)

    def copy_cases(self,x):
        if len(x)<self.batch:
            full=np.zeros((self.batch,3,64,64),dtype='f')
            full[:,2]=np.nan
            full[:len(x)]=x
            x=full
        arr=np.ascontiguousarray(x.transpose(1,0,2,3),dtype='f')
        assert arr.size==self.n*3
        call('cuMemcpyHtoD_v2',self.mem,U(arr.ctypes.data),U(arr.nbytes))

    def predict(self,x,params):
        self.forward(x,params)
        correction=np.empty((len(x),64,64),dtype='f')
        call('cuMemcpyDtoH_v2',U(correction.ctypes.data),U(self.mem.value+R*self.n*4),U(correction.nbytes))
        return x[:,0]+0.05*correction

    def grad(self,x,params):
        self.forward(x,params)
        out=np.empty(122,dtype='f')
        call('cuMemsetD32_v2',self.output,0,U(len(out)))
        for op in self.ops[10:]:
            call('cuLaunchKernel',op,self.n//128,1,1,128,1,1,0,None,self.args,None)
        call('cuMemcpyDtoH_v2',U(out.ctypes.data),self.output,U(out.nbytes))
        if not np.isfinite(out).all() or out[-1]==0:
            raise ValueError('Bad gradients')
        out/=out[-1]
        return out[120],[out[:112].reshape(14,8),out[112:120,None]]


def verify(backend,x,params):
    from nca import loss_grad
    loss,grad=backend.grad(x,params)
    ref,rgrad=loss_grad(*x.transpose(1,0,2,3),params)
    gap=max(np.max(np.abs(a-b)) for a,b in zip(grad,rgrad))
    print('GPU vs CPU loss',loss,ref,'max gradient discrepancy',gap,flush=True)
    # Compare against a 64-bit calculation too. The smoothed absolute loss
    # can amplify last-place prediction rounding near zero error.
    ref64,g64=loss_grad(*x.transpose(1,0,2,3).astype('d'),[p.astype('d') for p in params])
    rel=np.linalg.norm(np.concatenate([(a-b).ravel() for a,b in zip(grad,g64)]))/max(1e-8,np.linalg.norm(np.concatenate([a.ravel() for a in g64])))
    print('Relative gradient norm error vs double',rel,flush=True)
    assert abs(loss-ref)<1e-5 and abs(loss-ref64)<1e-5 and rel<0.001 and gap<0.0001


if __name__=='__main__':
    from nca import ROOT,initialise
    import time
    gpu=Backend(64)
    data=np.load(ROOT/'cache/full/00000.npy')
    p=initialise(wide=True)
    verify(gpu,data[:5],p)
    start=time.perf_counter()
    for i in range(100):
        gpu.grad(data[:64],p)
    print('Seconds per batch',(time.perf_counter()-start)/100)
