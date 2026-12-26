#![allow(non_camel_case_types)]
//! Fixed-width lanes with runtime-selected native instructions.

use std::{
    array::from_fn,
    iter::Sum,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

use num_traits::MulAdd;

#[derive(Clone, Copy)]
#[allow(dead_code)]
enum Backend {
    Scalar,
    Sse2,
    Avx,
    Avx512,
    Neon,
}

#[inline]
fn backend() -> Backend {
    static BACKEND: std::sync::OnceLock<Backend> = std::sync::OnceLock::new();

    *BACKEND.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx512f") {
                return Backend::Avx512;
            }
            if is_x86_feature_detected!("avx") {
                return Backend::Avx;
            }
            if is_x86_feature_detected!("sse2") {
                return Backend::Sse2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Backend::Neon;
        }

        Backend::Scalar
    })
}

/// Instruction set used for packed arithmetic.
#[inline]
pub fn simd_backend() -> &'static str {
    match backend() {
        Backend::Scalar => "Scalar",
        Backend::Sse2 => "SSE2",
        Backend::Avx => "AVX",
        Backend::Avx512 => "AVX-512",
        Backend::Neon => "NEON",
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn has_avx2_fma() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

macro_rules! packed {
    ($name:ident, $mask:ident, $f:ident, $n:expr, $calc:ident, $exp_fn:ident, $erfc_fn:ident, $fma_fn:ident) => {
        #[derive(Clone, Copy, Debug)]
        #[repr(transparent)]
        pub struct $name(pub [$f; $n]);

        #[derive(Clone, Copy, Debug)]
        pub struct $mask([bool; $n]);

        impl $mask {
            #[inline]
            pub fn any(self) -> bool {
                self.0.into_iter().any(|v| v)
            }
            #[inline]
            pub fn all(self) -> bool {
                self.0.into_iter().all(|v| v)
            }
            #[inline]
            pub fn select(self, yes: $name, no: $name) -> $name {
                $name(from_fn(|i| if self.0[i] { yes.0[i] } else { no.0[i] }))
            }
        }

        impl $name {
            #[inline]
            pub fn from_slice(slice: &[$f]) -> Self {
                Self(slice[..$n].try_into().unwrap())
            }
            #[inline]
            pub fn from_array(arr: [$f; $n]) -> Self {
                Self(arr)
            }
            #[inline]
            pub fn to_array(&self) -> [$f; $n] {
                self.0
            }
            /// # Safety
            /// `ptr` must reference at least this type's lane count of readable values.
            #[inline]
            pub unsafe fn load(ptr: *const $f) -> Self {
                Self(unsafe { ptr.cast::<[$f; $n]>().read_unaligned() })
            }
            #[inline]
            pub fn splat(val: $f) -> Self {
                Self([val; $n])
            }
            #[inline]
            pub fn sqrt(&self) -> Self {
                Self($calc::<$n, 4>(self.0, self.0))
            }
            #[inline]
            pub fn exp(&self) -> Self {
                Self($exp_fn::<$n>(&self.0))
            }
            #[inline]
            pub fn max(self, rhs: Self) -> Self {
                Self(from_fn(|i| self.0[i].max(rhs.0[i])))
            }
            #[inline]
            pub fn min(self, rhs: Self) -> Self {
                Self(from_fn(|i| self.0[i].min(rhs.0[i])))
            }
            #[inline]
            pub fn abs(self) -> Self {
                Self(self.0.map($f::abs))
            }
            #[inline]
            pub fn round(self) -> Self {
                Self(self.0.map($f::round))
            }
            #[inline]
            pub fn replace(mut self, index: usize, value: $f) -> Self {
                self.0[index] = value;

                self
            }
            #[inline]
            pub fn powi(self, n: i32) -> Self {
                if n == 2 {
                    return self * self;
                }

                let mut base = if n < 0 { Self::splat(1.) / self } else { self };
                let mut n = n.unsigned_abs();
                let mut result = Self::splat(1.);
                while n > 0 {
                    if n & 1 == 1 {
                        result *= base;
                    }
                    n >>= 1;
                    if n > 0 {
                        base *= base;
                    }
                }

                result
            }
            #[inline]
            pub fn lt(self, other: Self) -> $mask {
                $mask(from_fn(|i| self.0[i] < other.0[i]))
            }
            #[inline]
            pub fn gt(self, other: Self) -> $mask {
                $mask(from_fn(|i| self.0[i] > other.0[i]))
            }
            #[inline]
            pub fn eq(self, other: Self) -> $mask {
                $mask(from_fn(|i| self.0[i] == other.0[i]))
            }
            /// Maximum absolute error about 1.5e-7 for finite inputs.
            #[inline]
            pub fn erfc(self) -> Self {
                Self($erfc_fn::<$n>(&self.0))
            }
        }
        impl Default for $name {
            fn default() -> Self {
                Self::splat(0.)
            }
        }
        impl Neg for $name {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                Self(self.0.map(|v| -v))
            }
        }
        impl Add for $name {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self {
                Self($calc::<$n, 0>(self.0, rhs.0))
            }
        }
        impl Sub for $name {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self($calc::<$n, 1>(self.0, rhs.0))
            }
        }
        impl Mul for $name {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                Self($calc::<$n, 2>(self.0, rhs.0))
            }
        }
        impl Div for $name {
            type Output = Self;
            #[inline]
            fn div(self, rhs: Self) -> Self {
                Self($calc::<$n, 3>(self.0, rhs.0))
            }
        }
        impl AddAssign for $name {
            #[inline]
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }
        impl SubAssign for $name {
            #[inline]
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }
        impl MulAssign for $name {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = *self * rhs;
            }
        }
        impl DivAssign for $name {
            #[inline]
            fn div_assign(&mut self, rhs: Self) {
                *self = *self / rhs;
            }
        }
        impl MulAdd for $name {
            type Output = Self;
            #[inline]
            fn mul_add(self, b: Self, c: Self) -> Self {
                Self($fma_fn::<$n>(&self.0, &b.0, &c.0))
            }
        }
        impl Sum for $name {
            #[inline]
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::splat(0.), |a, b| a + b)
            }
        }
        impl<'a> Sum<&'a $name> for $name {
            #[inline]
            fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
                iter.copied().sum()
            }
        }
    };
}

packed!(
    f32x8,
    f32x8Mask,
    f32,
    8,
    calc_f32,
    exp_f32,
    erfc_f32,
    mul_add_f32
);
packed!(
    f32x16,
    f32x16Mask,
    f32,
    16,
    calc_f32,
    exp_f32,
    erfc_f32,
    mul_add_f32
);
packed!(
    f64x4,
    f64x4Mask,
    f64,
    4,
    calc_f64,
    exp_f64,
    erfc_f64,
    mul_add_f64
);
packed!(
    f64x8,
    f64x8Mask,
    f64,
    8,
    calc_f64,
    exp_f64,
    erfc_f64,
    mul_add_f64
);

#[inline(always)]
fn exp_f32<const N: usize>(a: &[f32; N]) -> [f32; N] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        return unsafe { x86::exp_f32_avx2_fma::<N>(a) };
    }
    a.map(f32::exp)
}

#[inline(always)]
fn exp_f64<const N: usize>(a: &[f64; N]) -> [f64; N] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        return unsafe { x86::exp_f64_avx2_fma::<N>(a) };
    }
    a.map(f64::exp)
}

#[inline(always)]
fn erfc_f32<const N: usize>(a: &[f32; N]) -> [f32; N] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        return unsafe { x86::erfc_f32_avx2_fma::<N>(a) };
    }
    from_fn(|i| {
        let v = a[i];
        let x = v.abs();
        let t = 1.0_f32 / (1.0_f32 + 0.3275911_f32 * x);
        let poly = ((((1.061405429_f32 * t - 1.453152027_f32) * t + 1.421413741_f32) * t
            - 0.284496736_f32)
            * t
            + 0.254829592_f32)
            * t;
        let result = poly * (-(x * x)).exp();
        if v < 0.0_f32 {
            2.0_f32 - result
        } else {
            result
        }
    })
}

#[inline(always)]
fn erfc_f64<const N: usize>(a: &[f64; N]) -> [f64; N] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        return unsafe { x86::erfc_f64_avx2_fma::<N>(a) };
    }
    from_fn(|i| {
        let v = a[i];
        let x = v.abs();
        let t = 1.0_f64 / (1.0_f64 + 0.3275911_f64 * x);
        let poly = ((((1.061405429_f64 * t - 1.453152027_f64) * t + 1.421413741_f64) * t
            - 0.284496736_f64)
            * t
            + 0.254829592_f64)
            * t;
        let result = poly * (-(x * x)).exp();
        if v < 0.0_f64 {
            2.0_f64 - result
        } else {
            result
        }
    })
}

#[inline(always)]
fn mul_add_f32<const N: usize>(a: &[f32; N], b: &[f32; N], c: &[f32; N]) -> [f32; N] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        if N >= 16 && matches!(backend(), Backend::Avx512) {
            return unsafe { x86::mul_add_f32_avx512::<N>(a, b, c) };
        }
        return unsafe { x86::mul_add_f32_avx2_fma::<N>(a, b, c) };
    }
    from_fn(|i| a[i].mul_add(b[i], c[i]))
}

#[inline(always)]
fn mul_add_f64<const N: usize>(a: &[f64; N], b: &[f64; N], c: &[f64; N]) -> [f64; N] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if (N >= 8 || cfg!(target_feature = "fma")) && has_avx2_fma() {
        if N >= 8 && matches!(backend(), Backend::Avx512) {
            return unsafe { x86::mul_add_f64_avx512::<N>(a, b, c) };
        }
        return unsafe { x86::mul_add_f64_avx2_fma::<N>(a, b, c) };
    }
    from_fn(|i| a[i].mul_add(b[i], c[i]))
}

#[inline(always)]
fn calc_f32<const N: usize, const OP: u8>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    // Inline lane arithmetic so a dispatched kernel can keep values in registers.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if OP < 4 {
        return from_fn(|i| match OP {
            0 => a[i] + b[i],
            1 => a[i] - b[i],
            2 => a[i] * b[i],
            _ => a[i] / b[i],
        });
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe {
        match backend() {
            Backend::Avx512 if N >= 16 => return x86::f32_avx512::<N, OP>(a, b),
            Backend::Avx512 | Backend::Avx => return x86::f32_avx::<N, OP>(a, b),
            Backend::Sse2 => return x86::f32_sse2::<N, OP>(a, b),
            _ => (),
        }
    }
    #[cfg(target_arch = "aarch64")]
    if cfg!(target_feature = "neon") || matches!(backend(), Backend::Neon) {
        return unsafe { neon::f32_neon::<N, OP>(a, b) };
    }

    from_fn(|i| match OP {
        0 => a[i] + b[i],
        1 => a[i] - b[i],
        2 => a[i] * b[i],
        3 => a[i] / b[i],
        _ => a[i].sqrt(),
    })
}

#[inline(always)]
fn calc_f64<const N: usize, const OP: u8>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    // Inline lane arithmetic so a dispatched kernel can keep values in registers.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if OP < 4 {
        return from_fn(|i| match OP {
            0 => a[i] + b[i],
            1 => a[i] - b[i],
            2 => a[i] * b[i],
            _ => a[i] / b[i],
        });
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe {
        match backend() {
            Backend::Avx512 if N >= 8 => return x86::f64_avx512::<N, OP>(a, b),
            Backend::Avx512 | Backend::Avx => return x86::f64_avx::<N, OP>(a, b),
            Backend::Sse2 => return x86::f64_sse2::<N, OP>(a, b),
            _ => (),
        }
    }
    #[cfg(target_arch = "aarch64")]
    if cfg!(target_feature = "neon") || matches!(backend(), Backend::Neon) {
        return unsafe { neon::f64_neon::<N, OP>(a, b) };
    }

    from_fn(|i| match OP {
        0 => a[i] + b[i],
        1 => a[i] - b[i],
        2 => a[i] * b[i],
        3 => a[i] / b[i],
        _ => a[i].sqrt(),
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[target_feature(enable = "sse2")]
    #[inline]
    pub(super) unsafe fn f32_sse2<const N: usize, const OP: u8>(
        a: [f32; N],
        b: [f32; N],
    ) -> [f32; N] {
        let mut out = [0.; N];
        assert_eq!(N % 4, 0);
        unsafe {
            for i in (0..N).step_by(4) {
                let a = _mm_loadu_ps(a.as_ptr().add(i));
                let b = _mm_loadu_ps(b.as_ptr().add(i));
                let v = match OP {
                    0 => _mm_add_ps(a, b),
                    1 => _mm_sub_ps(a, b),
                    2 => _mm_mul_ps(a, b),
                    3 => _mm_div_ps(a, b),
                    _ => _mm_sqrt_ps(a),
                };
                _mm_storeu_ps(out.as_mut_ptr().add(i), v);
            }
        }

        out
    }
    #[target_feature(enable = "avx")]
    #[inline]
    pub(super) unsafe fn f32_avx<const N: usize, const OP: u8>(
        a: [f32; N],
        b: [f32; N],
    ) -> [f32; N] {
        let mut out = [0.; N];
        assert_eq!(N % 8, 0);
        unsafe {
            for i in (0..N).step_by(8) {
                let a = _mm256_loadu_ps(a.as_ptr().add(i));
                let b = _mm256_loadu_ps(b.as_ptr().add(i));
                let v = match OP {
                    0 => _mm256_add_ps(a, b),
                    1 => _mm256_sub_ps(a, b),
                    2 => _mm256_mul_ps(a, b),
                    3 => _mm256_div_ps(a, b),
                    _ => _mm256_sqrt_ps(a),
                };
                _mm256_storeu_ps(out.as_mut_ptr().add(i), v);
            }
        }

        out
    }
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn f32_avx512<const N: usize, const OP: u8>(
        a: [f32; N],
        b: [f32; N],
    ) -> [f32; N] {
        let mut out = [0.; N];
        assert_eq!(N % 16, 0);
        unsafe {
            for i in (0..N).step_by(16) {
                let a = _mm512_loadu_ps(a.as_ptr().add(i));
                let b = _mm512_loadu_ps(b.as_ptr().add(i));
                let v = match OP {
                    0 => _mm512_add_ps(a, b),
                    1 => _mm512_sub_ps(a, b),
                    2 => _mm512_mul_ps(a, b),
                    3 => _mm512_div_ps(a, b),
                    _ => _mm512_sqrt_ps(a),
                };
                _mm512_storeu_ps(out.as_mut_ptr().add(i), v);
            }
        }

        out
    }
    #[target_feature(enable = "sse2")]
    #[inline]
    pub(super) unsafe fn f64_sse2<const N: usize, const OP: u8>(
        a: [f64; N],
        b: [f64; N],
    ) -> [f64; N] {
        let mut out = [0.; N];
        assert_eq!(N % 2, 0);
        unsafe {
            for i in (0..N).step_by(2) {
                let a = _mm_loadu_pd(a.as_ptr().add(i));
                let b = _mm_loadu_pd(b.as_ptr().add(i));
                let v = match OP {
                    0 => _mm_add_pd(a, b),
                    1 => _mm_sub_pd(a, b),
                    2 => _mm_mul_pd(a, b),
                    3 => _mm_div_pd(a, b),
                    _ => _mm_sqrt_pd(a),
                };
                _mm_storeu_pd(out.as_mut_ptr().add(i), v);
            }
        }

        out
    }
    #[target_feature(enable = "avx")]
    #[inline]
    pub(super) unsafe fn f64_avx<const N: usize, const OP: u8>(
        a: [f64; N],
        b: [f64; N],
    ) -> [f64; N] {
        let mut out = [0.; N];
        assert_eq!(N % 4, 0);
        unsafe {
            for i in (0..N).step_by(4) {
                let a = _mm256_loadu_pd(a.as_ptr().add(i));
                let b = _mm256_loadu_pd(b.as_ptr().add(i));
                let v = match OP {
                    0 => _mm256_add_pd(a, b),
                    1 => _mm256_sub_pd(a, b),
                    2 => _mm256_mul_pd(a, b),
                    3 => _mm256_div_pd(a, b),
                    _ => _mm256_sqrt_pd(a),
                };
                _mm256_storeu_pd(out.as_mut_ptr().add(i), v);
            }
        }

        out
    }
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn f64_avx512<const N: usize, const OP: u8>(
        a: [f64; N],
        b: [f64; N],
    ) -> [f64; N] {
        let mut out = [0.; N];
        assert_eq!(N % 8, 0);
        unsafe {
            for i in (0..N).step_by(8) {
                let a = _mm512_loadu_pd(a.as_ptr().add(i));
                let b = _mm512_loadu_pd(b.as_ptr().add(i));
                let v = match OP {
                    0 => _mm512_add_pd(a, b),
                    1 => _mm512_sub_pd(a, b),
                    2 => _mm512_mul_pd(a, b),
                    3 => _mm512_div_pd(a, b),
                    _ => _mm512_sqrt_pd(a),
                };
                _mm512_storeu_pd(out.as_mut_ptr().add(i), v);
            }
        }

        out
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn mul_add_f32_avx2_fma<const N: usize>(
        a: &[f32; N],
        b: &[f32; N],
        c: &[f32; N],
    ) -> [f32; N] {
        let mut out = [0.; N];
        assert_eq!(N % 8, 0);
        unsafe {
            for i in (0..N).step_by(8) {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i));
                let vc = _mm256_loadu_ps(c.as_ptr().add(i));
                _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(va, vb, vc));
            }
        }
        out
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn mul_add_f32_avx512<const N: usize>(
        a: &[f32; N],
        b: &[f32; N],
        c: &[f32; N],
    ) -> [f32; N] {
        let mut out = [0.; N];
        assert_eq!(N % 16, 0);
        unsafe {
            for i in (0..N).step_by(16) {
                let va = _mm512_loadu_ps(a.as_ptr().add(i));
                let vb = _mm512_loadu_ps(b.as_ptr().add(i));
                let vc = _mm512_loadu_ps(c.as_ptr().add(i));
                _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_fmadd_ps(va, vb, vc));
            }
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn mul_add_f64_avx2_fma<const N: usize>(
        a: &[f64; N],
        b: &[f64; N],
        c: &[f64; N],
    ) -> [f64; N] {
        let mut out = [0.; N];
        assert_eq!(N % 4, 0);
        unsafe {
            for i in (0..N).step_by(4) {
                let va = _mm256_loadu_pd(a.as_ptr().add(i));
                let vb = _mm256_loadu_pd(b.as_ptr().add(i));
                let vc = _mm256_loadu_pd(c.as_ptr().add(i));
                _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_fmadd_pd(va, vb, vc));
            }
        }
        out
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn mul_add_f64_avx512<const N: usize>(
        a: &[f64; N],
        b: &[f64; N],
        c: &[f64; N],
    ) -> [f64; N] {
        let mut out = [0.; N];
        assert_eq!(N % 8, 0);
        unsafe {
            for i in (0..N).step_by(8) {
                let va = _mm512_loadu_pd(a.as_ptr().add(i));
                let vb = _mm512_loadu_pd(b.as_ptr().add(i));
                let vc = _mm512_loadu_pd(c.as_ptr().add(i));
                _mm512_storeu_pd(out.as_mut_ptr().add(i), _mm512_fmadd_pd(va, vb, vc));
            }
        }
        out
    }

    #[inline(always)]
    unsafe fn splat_f64_bits(bits: u64) -> __m256d {
        unsafe { _mm256_castsi256_pd(_mm256_set1_epi64x(bits as i64)) }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn exp_f64x4_fast(x: __m256d) -> __m256d {
        unsafe {
            let magic = splat_f64_bits(0x4338_0000_0000_0000);
            let qm = _mm256_fmadd_pd(x, splat_f64_bits(0x3ff7_1547_652b_82fe), magic);
            let qf = _mm256_sub_pd(qm, magic);
            let r_hi = _mm256_fmadd_pd(qf, splat_f64_bits(0xbfe6_2e42_fefa_0000), x);
            let r = _mm256_fmadd_pd(qf, splat_f64_bits(0xbd7c_f79a_bc9e_3b3a), r_hi);

            let r2 = _mm256_mul_pd(r, r);
            let r4 = _mm256_mul_pd(r2, r2);
            let r8 = _mm256_mul_pd(r4, r4);
            let p0 = _mm256_fmadd_pd(
                r,
                splat_f64_bits(0x3fc5_5555_5555_5555),
                splat_f64_bits(0x3fe0_0000_0000_0000),
            );
            let p1 = _mm256_fmadd_pd(
                r,
                splat_f64_bits(0x3f81_1111_1111_1111),
                splat_f64_bits(0x3fa5_5555_5555_5555),
            );
            let p2 = _mm256_fmadd_pd(
                r,
                splat_f64_bits(0x3f2a_01a0_1a01_a01a),
                splat_f64_bits(0x3f56_c16c_16c1_6c17),
            );
            let p3 = _mm256_fmadd_pd(
                r,
                splat_f64_bits(0x3ec7_1de3_a556_c734),
                splat_f64_bits(0x3efa_01a0_1a01_a01a),
            );
            let p4 = _mm256_fmadd_pd(
                r,
                splat_f64_bits(0x3e5a_e645_67f5_44e4),
                splat_f64_bits(0x3e92_7e4f_b778_9f5c),
            );
            let p5 = _mm256_fmadd_pd(
                r,
                splat_f64_bits(0x3de6_1246_13a8_6d09),
                splat_f64_bits(0x3e21_eed8_eff8_d898),
            );
            let q0 = _mm256_fmadd_pd(r2, p1, p0);
            let q1 = _mm256_fmadd_pd(r2, p3, p2);
            let q2 = _mm256_fmadd_pd(r2, p5, p4);
            let lo = _mm256_fmadd_pd(r4, q1, q0);
            let p = _mm256_fmadd_pd(r8, q2, lo);
            let ep = _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_fmadd_pd(r2, p, r));

            let scale_bits = _mm256_add_epi64(
                _mm256_slli_epi64(_mm256_castpd_si256(qm), 52),
                _mm256_set1_epi64x(0x3ff0_0000_0000_0000u64 as i64),
            );
            _mm256_mul_pd(ep, _mm256_castsi256_pd(scale_bits))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn exp_f64_avx2_fma<const N: usize>(a: &[f64; N]) -> [f64; N] {
        let mut out = [0.; N];
        assert_eq!(N % 4, 0);
        unsafe {
            let abs_mask = _mm256_set1_epi64x(0x7fff_ffff_ffff_ffffu64 as i64);
            let fast_lim = _mm256_set1_epi64x(0x4085_e000_0000_0000u64 as i64);
            for i in (0..N).step_by(4) {
                let vx = _mm256_loadu_pd(a.as_ptr().add(i));
                let abs_x = _mm256_and_si256(_mm256_castpd_si256(vx), abs_mask);
                let over = _mm256_cmpgt_epi64(abs_x, fast_lim);
                if _mm256_testz_si256(over, over) != 0 {
                    _mm256_storeu_pd(out.as_mut_ptr().add(i), exp_f64x4_fast(vx));
                } else {
                    for j in 0..4 {
                        out[i + j] = a[i + j].exp();
                    }
                }
            }
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn erfc_f64_avx2_fma<const N: usize>(a: &[f64; N]) -> [f64; N] {
        let mut out = [0.; N];
        assert_eq!(N % 4, 0);
        unsafe {
            let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffffu64 as i64));
            let sign_mask =
                _mm256_castsi256_pd(_mm256_set1_epi64x(0x8000_0000_0000_0000u64 as i64));
            let fast_lim = _mm256_set1_epi64x(0x4085_e000_0000_0000u64 as i64);
            let one = _mm256_set1_pd(1.0);
            let two = _mm256_set1_pd(2.0);
            let zero = _mm256_setzero_pd();
            let p_scale = _mm256_set1_pd(0.3275911);
            let a1 = _mm256_set1_pd(0.254829592);
            let a2 = _mm256_set1_pd(-0.284496736);
            let a3 = _mm256_set1_pd(1.421413741);
            let a4 = _mm256_set1_pd(-1.453152027);
            let a5 = _mm256_set1_pd(1.061405429);

            for i in (0..N).step_by(4) {
                let v = _mm256_loadu_pd(a.as_ptr().add(i));
                let x = _mm256_and_pd(v, abs_mask);
                let t = _mm256_div_pd(one, _mm256_fmadd_pd(p_scale, x, one));
                let poly = _mm256_fmadd_pd(a5, t, a4);
                let poly = _mm256_fmadd_pd(poly, t, a3);
                let poly = _mm256_fmadd_pd(poly, t, a2);
                let poly = _mm256_fmadd_pd(poly, t, a1);
                let poly = _mm256_mul_pd(poly, t);

                let neg_x2 = _mm256_xor_pd(_mm256_mul_pd(x, x), sign_mask);
                let abs_n2 = _mm256_and_si256(
                    _mm256_castpd_si256(neg_x2),
                    _mm256_set1_epi64x(0x7fff_ffff_ffff_ffffu64 as i64),
                );
                let over = _mm256_cmpgt_epi64(abs_n2, fast_lim);
                let exp_v = if _mm256_testz_si256(over, over) != 0 {
                    exp_f64x4_fast(neg_x2)
                } else {
                    let mut tmp = [0.0f64; 4];
                    _mm256_storeu_pd(tmp.as_mut_ptr(), neg_x2);
                    for lane in &mut tmp {
                        *lane = lane.exp();
                    }
                    _mm256_loadu_pd(tmp.as_ptr())
                };

                let res = _mm256_mul_pd(poly, exp_v);
                let neg_mask = _mm256_cmp_pd(v, zero, _CMP_LT_OQ);
                let final_v = _mm256_blendv_pd(res, _mm256_sub_pd(two, res), neg_mask);
                _mm256_storeu_pd(out.as_mut_ptr().add(i), final_v);
            }
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn exp_f32x8_fast(x: __m256) -> __m256 {
        let inv_ln2 = _mm256_set1_ps(1.4426950408889634_f32);
        let neg_ln2_hi = _mm256_set1_ps(-0.693145751953125_f32);
        let neg_ln2_lo = _mm256_set1_ps(-1.428606765330187e-6_f32);

        let qf = _mm256_round_ps(
            _mm256_mul_ps(x, inv_ln2),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r_hi = _mm256_fmadd_ps(qf, neg_ln2_hi, x);
        let r = _mm256_fmadd_ps(qf, neg_ln2_lo, r_hi);

        let r2 = _mm256_mul_ps(r, r);
        let r4 = _mm256_mul_ps(r2, r2);
        let p0 = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0 / 6.0), _mm256_set1_ps(0.5));
        let p1 = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0 / 120.0), _mm256_set1_ps(1.0 / 24.0));
        let p2 = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0 / 5040.0), _mm256_set1_ps(1.0 / 720.0));
        let q0 = _mm256_fmadd_ps(r2, p1, p0);
        let p = _mm256_fmadd_ps(r4, p2, q0);
        let ep = _mm256_add_ps(_mm256_set1_ps(1.0), _mm256_fmadd_ps(r2, p, r));

        let qi = _mm256_cvtps_epi32(qf);
        let scale_bits = _mm256_slli_epi32(_mm256_add_epi32(qi, _mm256_set1_epi32(127)), 23);
        _mm256_mul_ps(ep, _mm256_castsi256_ps(scale_bits))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn exp_f32_avx2_fma<const N: usize>(a: &[f32; N]) -> [f32; N] {
        let mut out = [0.; N];
        assert_eq!(N % 8, 0);
        unsafe {
            let abs_mask = _mm256_set1_epi32(0x7fff_ffffu32 as i32);
            let fast_lim = _mm256_set1_epi32(0x42ae_0000u32 as i32); // 87.0f32
            for i in (0..N).step_by(8) {
                let vx = _mm256_loadu_ps(a.as_ptr().add(i));
                let abs_x = _mm256_and_si256(_mm256_castps_si256(vx), abs_mask);
                let over = _mm256_cmpgt_epi32(abs_x, fast_lim);
                if _mm256_testz_si256(over, over) != 0 {
                    _mm256_storeu_ps(out.as_mut_ptr().add(i), exp_f32x8_fast(vx));
                } else {
                    for j in 0..8 {
                        out[i + j] = a[i + j].exp();
                    }
                }
            }
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn erfc_f32_avx2_fma<const N: usize>(a: &[f32; N]) -> [f32; N] {
        let mut out = [0.; N];
        assert_eq!(N % 8, 0);
        unsafe {
            let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
            let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x8000_0000u32 as i32));
            let fast_lim = _mm256_set1_epi32(0x42ae_0000u32 as i32);
            let one = _mm256_set1_ps(1.0);
            let two = _mm256_set1_ps(2.0);
            let zero = _mm256_setzero_ps();
            let p_scale = _mm256_set1_ps(0.3275911);
            let a1 = _mm256_set1_ps(0.254829592);
            let a2 = _mm256_set1_ps(-0.284496736);
            let a3 = _mm256_set1_ps(1.421413741);
            let a4 = _mm256_set1_ps(-1.453152027);
            let a5 = _mm256_set1_ps(1.061405429);

            for i in (0..N).step_by(8) {
                let v = _mm256_loadu_ps(a.as_ptr().add(i));
                let x = _mm256_and_ps(v, abs_mask);
                let t = _mm256_div_ps(one, _mm256_fmadd_ps(p_scale, x, one));
                let poly = _mm256_fmadd_ps(a5, t, a4);
                let poly = _mm256_fmadd_ps(poly, t, a3);
                let poly = _mm256_fmadd_ps(poly, t, a2);
                let poly = _mm256_fmadd_ps(poly, t, a1);
                let poly = _mm256_mul_ps(poly, t);

                let neg_x2 = _mm256_xor_ps(_mm256_mul_ps(x, x), sign_mask);
                let abs_n2 = _mm256_and_si256(
                    _mm256_castps_si256(neg_x2),
                    _mm256_set1_epi32(0x7fff_ffffu32 as i32),
                );
                let over = _mm256_cmpgt_epi32(abs_n2, fast_lim);
                let exp_v = if _mm256_testz_si256(over, over) != 0 {
                    exp_f32x8_fast(neg_x2)
                } else {
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), neg_x2);
                    for lane in &mut tmp {
                        *lane = lane.exp();
                    }
                    _mm256_loadu_ps(tmp.as_ptr())
                };

                let res = _mm256_mul_ps(poly, exp_v);
                let neg_mask = _mm256_cmp_ps(v, zero, _CMP_LT_OQ);
                let final_v = _mm256_blendv_ps(res, _mm256_sub_ps(two, res), neg_mask);
                _mm256_storeu_ps(out.as_mut_ptr().add(i), final_v);
            }
        }
        out
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn f32_neon<const N: usize, const OP: u8>(
        a: [f32; N],
        b: [f32; N],
    ) -> [f32; N] {
        let mut out = [0.; N];
        assert_eq!(N % 4, 0);
        unsafe {
            for i in (0..N).step_by(4) {
                let a = vld1q_f32(a.as_ptr().add(i));
                let b = vld1q_f32(b.as_ptr().add(i));
                let v = match OP {
                    0 => vaddq_f32(a, b),
                    1 => vsubq_f32(a, b),
                    2 => vmulq_f32(a, b),
                    3 => vdivq_f32(a, b),
                    _ => vsqrtq_f32(a),
                };
                vst1q_f32(out.as_mut_ptr().add(i), v);
            }
        }

        out
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn f64_neon<const N: usize, const OP: u8>(
        a: [f64; N],
        b: [f64; N],
    ) -> [f64; N] {
        let mut out = [0.; N];
        assert_eq!(N % 2, 0);
        unsafe {
            for i in (0..N).step_by(2) {
                let a = vld1q_f64(a.as_ptr().add(i));
                let b = vld1q_f64(b.as_ptr().add(i));
                let v = match OP {
                    0 => vaddq_f64(a, b),
                    1 => vsubq_f64(a, b),
                    2 => vmulq_f64(a, b),
                    3 => vdivq_f64(a, b),
                    _ => vsqrtq_f64(a),
                };
                vst1q_f64(out.as_mut_ptr().add(i), v);
            }
        }

        out
    }
}
