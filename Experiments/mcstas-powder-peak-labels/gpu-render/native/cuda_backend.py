"""Small Windows CUDA Driver/NVRTC binding. Only NumPy and the installed CUDA toolkit are used."""
from pathlib import Path
import ctypes as C
import os
import numpy as np


class Cuda:
    def __init__(self,source):
        toolkit=Path(os.environ.get('CUDA_PATH',r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'))
        self.dll_path=os.add_dll_directory(str(toolkit/'bin'))
        # Toolkit 12.6 can ship an alternative DLL without its matching builtins.
        libraries = sorted(p for p in (toolkit/'bin').glob('nvrtc64_*.dll')
                           if not p.name.lower().endswith('.alt.dll'))
        if not libraries:
            raise FileNotFoundError('Standard NVRTC compiler missing in ' + str(toolkit/'bin'))
        self.rt=C.WinDLL(str(libraries[0]))
        self.driver=C.WinDLL('nvcuda.dll')
        self.call('cuInit',0)
        device=C.c_int(); self.call('cuDeviceGet',C.byref(device),0)
        buf=C.create_string_buffer(256)
        self.call('cuDeviceGetName',buf,256,device)
        self.name=buf.value.decode()
        if '4070' not in self.name: raise RuntimeError('Unexpected device: '+self.name)
        self.ctx=C.c_void_p()
        self.call('cuCtxCreate_v2',C.byref(self.ctx),0,device)
        prog=C.c_void_p()
        self.nv('nvrtcCreateProgram',C.byref(prog),source,b'powder.cu',0,None,None)
        opts=(C.c_char_p*2)(b'--gpu-architecture=compute_89',b'--std=c++14')
        status=self.rt.nvrtcCompileProgram(prog,2,opts)
        if status:
            size=C.c_size_t();self.nv('nvrtcGetProgramLogSize',prog,C.byref(size))
            log=C.create_string_buffer(size.value);self.nv('nvrtcGetProgramLog',prog,log)
            raise RuntimeError(log.value.decode(errors='replace'))
        size=C.c_size_t();self.nv('nvrtcGetPTXSize',prog,C.byref(size))
        ptx=C.create_string_buffer(size.value);self.nv('nvrtcGetPTX',prog,ptx)
        self.nv('nvrtcDestroyProgram',C.byref(prog))
        self.module=C.c_void_p();self.kernel=C.c_void_p()
        self.call('cuModuleLoadData',C.byref(self.module),ptx)
        self.call('cuModuleGetFunction',C.byref(self.kernel),self.module,b'scatter')
        self.beams={}
        self.out=np.zeros((5,512,512))
        self.out_dev=self.allocate(self.out.nbytes)
    def call(self,name,*args):
        err=getattr(self.driver,name)(*args)
        if err:
            msg=C.c_char_p()
            self.driver.cuGetErrorString(err,C.byref(msg))
            raise RuntimeError(f'{name}: CUDA {err} {msg.value!r}')
    def nv(self,name,*args):
        err=getattr(self.rt,name)(*args)
        if err: raise RuntimeError(f'{name}: NVRTC {err}')
    def allocate(self,n):
        ptr=C.c_uint64()
        self.call('cuMemAlloc_v2',C.byref(ptr),C.c_size_t(n))
        return ptr
    def upload(self,array):
        array=np.ascontiguousarray(array,dtype='float64')
        ptr=self.allocate(array.nbytes)
        self.call('cuMemcpyHtoD_v2',ptr,C.c_void_p(array.ctypes.data),C.c_size_t(array.nbytes))
        return ptr
    def run(self,beam_key,rays,seed,inputs):
        if beam_key not in self.beams: self.beams[beam_key]=self.upload(rays)
        q,s,prefix,fraction,absorb,inc=inputs
        terms=[self.upload(arr) for arr in (q,s,prefix,fraction)]
        try:
            self.call('cuMemsetD8_v2',self.out_dev,0,C.c_size_t(self.out.nbytes))
            args=[C.c_int(len(rays)),self.beams[beam_key],C.c_uint64(seed),*terms,C.c_int(len(q)),
                  C.c_double(absorb),C.c_double(inc),self.out_dev]
            pointers=(C.c_void_p*len(args))(*[C.addressof(arg) for arg in args])
            self.call('cuLaunchKernel',self.kernel,(len(rays)*16+255)//256,1,1,256,1,1,0,None,pointers,None)
            self.call('cuCtxSynchronize')
            self.call('cuMemcpyDtoH_v2',C.c_void_p(self.out.ctypes.data),self.out_dev,C.c_size_t(self.out.nbytes))
            return self.out
        finally:
            for term in terms:self.call('cuMemFree_v2',term)
