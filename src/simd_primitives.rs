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

macro_rules! packed {
    ($name:ident, $mask:ident, $f:ident, $n:expr, $calc:ident) => {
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
                Self(self.0.map($f::exp))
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
                let s = Self::splat;
                let x = self.abs();
                let t = s(1.) / (s(1.) + s(0.3275911) * x);
                let poly = ((((s(1.061405429) * t - s(1.453152027)) * t + s(1.421413741)) * t
                    - s(0.284496736))
                    * t
                    + s(0.254829592))
                    * t;
                let result = poly * (-(x * x)).exp();

                self.lt(s(0.)).select(s(2.) - result, result)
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
                Self(from_fn(|i| self.0[i].mul_add(b.0[i], c.0[i])))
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

packed!(f32x8, f32x8Mask, f32, 8, calc_f32);
packed!(f32x16, f32x16Mask, f32, 16, calc_f32);
packed!(f64x4, f64x4Mask, f64, 4, calc_f64);
packed!(f64x8, f64x8Mask, f64, 8, calc_f64);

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
