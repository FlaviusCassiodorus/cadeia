use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign};
pub type DefaultElement = f64;

/// Scalar types
pub trait ScalarElement: Element + std::fmt::Display {
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn from_f32(value: f32) -> Self;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
}

pub trait Element:
    Copy
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + PartialEq
    + PartialOrd
{
    fn zero() -> Self;
    fn one() -> Self;
    fn abs(self) -> Self;
    fn from_usize(value: usize) -> Self;
}

macro_rules! impl_element_float {
    ($t:ty) => {
        impl Element for $t {
            fn zero() -> $t {
                0.0
            }
            fn one() -> $t {
                1.0
            }
            fn abs(self) -> $t {
                <$t>::abs(self)
            }
            fn from_usize(value: usize) -> $t {
                value as $t
            }
        }
        impl ScalarElement for $t {
            fn sqrt(self) -> $t {
                <$t>::sqrt(self)
            }
            fn exp(self) -> $t {
                <$t>::exp(self)
            }
            fn ln(self) -> $t {
                <$t>::ln(self)
            }
            fn from_f32(value: f32) -> $t {
                value as $t
            }
            fn from_f64(value: f64) -> $t {
                value as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    };
}

macro_rules! impl_element_signed {
    ($t:ty) => {
        impl Element for $t {
            fn zero() -> $t {
                0
            }
            fn one() -> $t {
                1
            }
            fn abs(self) -> $t {
                <$t>::abs(self)
            }
            fn from_usize(value: usize) -> $t {
                value as $t
            }
        }
    };
}
macro_rules! impl_element_unsigned {
    ($t:ty) => {
        impl Element for $t {
            fn zero() -> $t {
                0
            }
            fn one() -> $t {
                1
            }
            fn abs(self) -> $t {
                self
            }
            fn from_usize(value: usize) -> $t {
                value as $t
            }
        }
    };
}
impl_element_float!(f32);
impl_element_float!(f64);

impl_element_signed!(i8);
impl_element_signed!(i16);
impl_element_signed!(i32);
impl_element_signed!(i64);
impl_element_signed!(i128);
impl_element_signed!(isize);
impl_element_unsigned!(u8);
impl_element_unsigned!(u16);
impl_element_unsigned!(u32);
impl_element_unsigned!(u64);
impl_element_unsigned!(u128);
impl_element_unsigned!(usize);
