//! Fallible subset of the CUDA 12.9 64-bit C ABI. Keep libraries alive for all
//! function pointers. cudarc 0.17.8 Lib::new expects every symbol, even unused ones.
use anyhow::{Context, Result, ensure};
use libloading::Library;
use std::{
    ffi::{c_char, c_void},
    path::Path,
};

pub type Handle = *mut c_void;
pub type Device = u64;
macro_rules! library {
    ($ty:ident { $($name:ident($($arg:ty),*)),* $(,)? }) => {
        #[allow(non_snake_case)]
        pub struct $ty {
            _library: Library,
            $(pub $name: unsafe extern "C" fn($($arg),*)->i32),*
        }
        impl $ty {
            pub unsafe fn open(path:&Path)->Result<Self>{
                // SAFETY: caller supplies native libraries from trusted locations only.
                let library=unsafe{Library::new(path)}.with_context(||format!("无法加载 {}",path.display()))?;
                Ok(Self {
                    // SAFETY: signatures match the x64 driver and cuBLASLt headers;
                    // a missing entry point returns an error before any device use.
                    $($name: *unsafe{library.get(concat!(stringify!($name),"\0").as_bytes())}.context(concat!("缺少 CUDA 符号 ",stringify!($name)))?,)*
                    _library:library,
                })
            }
        }
    };
}

library!(Driver {
    cuInit(u32), cuDriverGetVersion(*mut i32),cuDeviceGetCount(*mut i32),cuDeviceGet(*mut i32,i32),
    cuDeviceGetUuid_v2(*mut [u8;16],i32),cuDeviceGetAttribute(*mut i32,i32,i32),cuCtxCreate_v2(*mut Handle,u32,i32),cuCtxDestroy_v2(Handle),
    cuCtxGetCurrent(*mut Handle),cuCtxSynchronize(),cuCtxPushCurrent_v2(Handle),cuCtxPopCurrent_v2(*mut Handle),
    cuModuleLoadData(*mut Handle,*const c_void),cuModuleUnload(Handle),
    cuModuleGetFunction(*mut Handle,Handle,*const c_char),
    cuMemAlloc_v2(*mut Device,usize),cuMemFree_v2(Device),
    cuMemcpyHtoD_v2(Device,*const c_void,usize),cuMemcpyDtoH_v2(*mut c_void,Device,usize),
    cuMemHostAlloc(*mut Handle,usize,u32),cuMemFreeHost(Handle),
    cuMemcpyHtoDAsync_v2(Device,*const c_void,usize,Handle),cuMemcpyDtoHAsync_v2(Handle,Device,usize,Handle),
    cuStreamCreate(*mut Handle,u32),cuStreamDestroy_v2(Handle),cuStreamSynchronize(Handle),
    cuStreamBeginCapture_v2(Handle,i32),cuStreamEndCapture(Handle,*mut Handle),
    cuGraphInstantiateWithFlags(*mut Handle,Handle,u64),cuGraphExecDestroy(Handle),cuGraphDestroy(Handle),
    cuGraphGetNodes(Handle,*mut Handle,*mut usize),cuGraphNodeGetType(Handle,*mut i32),cuGraphLaunch(Handle,Handle),
    cuLaunchKernel(Handle,u32,u32,u32,u32,u32,u32,u32,Handle,*mut Handle,*mut Handle),
});
library!(Lt {
    cublasLtCreate(*mut Handle),cublasLtDestroy(Handle),
    cublasLtMatmulDescCreate(*mut Handle,i32,i32),cublasLtMatmulDescDestroy(Handle),
    cublasLtMatmulDescSetAttribute(Handle,i32,*const c_void,usize),
    cublasLtMatrixLayoutCreate(*mut Handle,i32,u64,u64,i64),cublasLtMatrixLayoutDestroy(Handle),
    cublasLtMatrixLayoutSetAttribute(Handle,i32,*const c_void,usize),
    cublasLtMatmul(Handle,Handle,*const c_void,*const c_void,Handle,*const c_void,Handle,*const c_void,*const c_void,Handle,Handle,Handle,*const c_void,Handle,usize,Handle),
});

pub fn check(code: i32, op: &str) -> Result<()> {
    ensure!(code == 0, "{op} 失败，状态码 {code}");
    Ok(())
}

pub fn compatible(version: i32, devices: i32, ordinal: i32) -> Result<()> {
    ensure!(
        version >= 12090,
        "CUDA 驱动过旧，需要 ≥12.9，当前 {version}"
    );
    ensure!(
        (0..devices).contains(&ordinal),
        "无可用 CUDA 设备 {ordinal}"
    );
    Ok(())
}

impl Driver {
    pub fn device(&self, ordinal: i32) -> Result<i32> {
        let (mut version, mut count, mut dev, mut major, mut minor) = (0, 0, 0, 0, 0);
        // SAFETY: writable scalar outputs, valid device obtained from enumerated ordinal.
        unsafe {
            check((self.cuInit)(0), "CUDA 初始化（检查设备与驱动）")?;
            check(
                (self.cuDriverGetVersion)(&mut version),
                "cuDriverGetVersion",
            )?;
            check((self.cuDeviceGetCount)(&mut count), "cuDeviceGetCount")?;
            compatible(version, count, ordinal)?;
            check((self.cuDeviceGet)(&mut dev, ordinal), "cuDeviceGet")?;
            check(
                (self.cuDeviceGetAttribute)(&mut major, 75, dev),
                "compute major",
            )?;
            check(
                (self.cuDeviceGetAttribute)(&mut minor, 76, dev),
                "compute minor",
            )?;
        }
        ensure!(
            (major, minor) == (8, 9),
            "当前仅提供 sm_89，实际为 sm_{major}{minor}"
        );
        Ok(dev)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_old_invisible_or_missing_without_loading_cuda() {
        assert!(compatible(12080, 1, 0).is_err());
        assert!(compatible(13000, 0, 0).is_err());
        assert!(compatible(13000, 1, -1).is_err());
        assert!(compatible(13000, 1, 0).is_ok());
        assert!(unsafe { Driver::open(Path::new("/nonexistent/vm/no-such-driver")) }.is_err());
    }
}
