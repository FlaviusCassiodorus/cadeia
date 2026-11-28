mod element;
mod format;
mod owned;
mod view;

pub use element::{DefaultElement, Element, ScalarElement};
pub mod matmul;
pub use owned::MatrixOwned;
pub use view::{
    MatrixLayout, MatrixView, MatrixViewMut, MatrixViewRead, MatrixViewWrite, add_broadcast_assign,
    sum_broadcast_assign,
};
