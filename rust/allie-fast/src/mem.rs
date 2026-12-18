//! Memory of the kernel's: zeroed, its pages given when first touched, on the toucher's NUMA node.

use std::marker::PhantomData;

pub struct Mem<T> {
    p: *mut T,
    n: usize,
    _t: PhantomData<T>,
}

unsafe impl<T> Send for Mem<T> {}
unsafe impl<T> Sync for Mem<T> {}

impl<T: Copy> Mem<T> {
    /// n zeros; huge: in pages of 2 MB, if the system has them.
    pub fn new(n: usize, huge: bool) -> Mem<T> {
        if n == 0 {
            return Mem { p: std::ptr::null_mut(), n, _t: PhantomData };
        }
        unsafe {
            let bytes = n * size_of::<T>();
            let p = libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0);
            assert!(p != libc::MAP_FAILED, "no memory: {bytes} bytes");
            libc::madvise(p, bytes, if huge { libc::MADV_HUGEPAGE } else { libc::MADV_NOHUGEPAGE });
            Mem { p: p as *mut T, n, _t: PhantomData }
        }
    }

    /// At least n; what was in it is lost if it grows.
    pub fn grow(&mut self, n: usize) {
        if n > self.n {
            *self = Mem::new(n.max(2 * self.n), n * size_of::<T>() > 1 << 22);
        }
    }

    /// Where number i is: threads write disjoint parts through it.
    #[inline(always)]
    pub fn at(&self, i: usize) -> *mut T {
        debug_assert!(i <= self.n);
        unsafe { self.p.add(i) }
    }
}

impl<T: Copy> Default for Mem<T> {
    fn default() -> Mem<T> {
        Mem::new(0, false)
    }
}

impl<T> Drop for Mem<T> {
    fn drop(&mut self) {
        if self.n > 0 {
            unsafe { libc::munmap(self.p as *mut libc::c_void, self.n * size_of::<T>()) };
        }
    }
}
