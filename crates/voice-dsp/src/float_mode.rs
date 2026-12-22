//! Scoped, thread-local denormal handling. Restore host state on return/unwind.
use std::marker::PhantomData;

#[must_use]
pub struct FlushDenormals {
    previous: u64,
    _same_thread: PhantomData<*mut ()>,
}

#[cfg(target_arch = "x86_64")]
fn read() -> u64 {
    let mut word = 0u32;
    // SAFETY: x86-64 has SSE2; stmxcsr writes exactly four bytes.
    unsafe {
        core::arch::asm!("stmxcsr [{ptr}]",ptr=in(reg) &mut word,options(nostack,preserves_flags));
    }
    word.into()
}
#[cfg(target_arch = "x86_64")]
fn write(value: u64) {
    let word = value as u32;
    // SAFETY: only FTZ/DAZ on the x86-64-v2 baseline, or the saved MXCSR.
    unsafe {
        core::arch::asm!("ldmxcsr [{ptr}]",ptr=in(reg) &word,options(nostack,preserves_flags));
    }
}
#[cfg(target_arch = "aarch64")]
fn read() -> u64 {
    let word: u64;
    // SAFETY: FPCR is accessible in user mode on Apple Silicon.
    unsafe {
        core::arch::asm!("mrs {}, fpcr",out(reg) word,options(nostack,preserves_flags));
    }
    word
}
#[cfg(target_arch = "aarch64")]
fn write(value: u64) {
    // SAFETY: only FZ or restoration of the saved FPCR.
    unsafe {
        core::arch::asm!("msr fpcr, {}",in(reg) value,options(nostack,preserves_flags));
    }
}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn read() -> u64 {
    0
}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn write(_: u64) {}

pub fn flush_denormals() -> FlushDenormals {
    let previous = read();
    #[cfg(target_arch = "x86_64")]
    write(previous | (1 << 15) | (1 << 6));
    #[cfg(target_arch = "aarch64")]
    write(previous | (1 << 24));
    FlushDenormals {
        previous,
        _same_thread: PhantomData,
    }
}
impl Drop for FlushDenormals {
    fn drop(&mut self) {
        write(self.previous);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nesting_restores_control_word() {
        let saved = read();
        {
            let _outer = flush_denormals();
            {
                let _inner = flush_denormals();
            }
            #[cfg(target_arch = "x86_64")]
            assert_eq!(read() & 0x8040, 0x8040);
            #[cfg(target_arch = "aarch64")]
            assert_ne!(read() & (1 << 24), 0);
        }
        assert_eq!(read(), saved);
    }
}
