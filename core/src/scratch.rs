//! Per-query scratch arrays that are not re-allocated and re-initialised for every query.
//!
//! A search over a graph with n vertices needs several n-sized arrays (distances, parents, flags).
//! Allocating and filling them costs O(n) per query, which dwarfs a query that touches only a few
//! hundred vertices (a contraction hierarchy query on a million-vertex graph). `ScratchVec` takes a
//! ready array from a thread-local pool and, on drop, resets only the entries that were written
//! before returning it, so setup is O(touched entries).
use std::cell::RefCell;
use std::ops::{Deref, Index, IndexMut};

const POOL_LIMIT: usize = 24;

pub trait Slot: Copy + PartialEq + 'static {
    fn take(len: usize, fill: Self) -> Vec<Self>;
    fn give(fill: Self, v: Vec<Self>);
}

macro_rules! slot {
    ($t:ty, $pool:ident) => {
        thread_local! {
            static $pool: RefCell<Vec<($t, Vec<$t>)>> = const { RefCell::new(Vec::new()) };
        }
        impl Slot for $t {
            fn take(len: usize, fill: Self) -> Vec<Self> {
                $pool.with(|p| {
                    let mut p = p.borrow_mut();
                    match p.iter().position(|(f, v)| *f == fill && v.len() == len) {
                        Some(i) => p.swap_remove(i).1,
                        None => vec![fill; len],
                    }
                })
            }
            fn give(fill: Self, v: Vec<Self>) {
                $pool.with(|p| {
                    let mut p = p.borrow_mut();
                    if p.len() < POOL_LIMIT {
                        p.push((fill, v));
                    }
                })
            }
        }
    };
}
slot!(u64, POOL_U64);
slot!(u32, POOL_U32);
slot!(bool, POOL_BOOL);

/// An array of `len` entries, all equal to `fill` when created.
pub struct ScratchVec<T: Slot> {
    v: Vec<T>,
    fill: T,
    touched: Vec<u32>,
}

impl<T: Slot> ScratchVec<T> {
    pub fn new(len: usize, fill: T) -> Self {
        ScratchVec { v: T::take(len, fill), fill, touched: Vec::new() }
    }
}

impl<T: Slot> Deref for ScratchVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.v
    }
}

impl<T: Slot> Index<usize> for ScratchVec<T> {
    type Output = T;
    fn index(&self, i: usize) -> &T {
        &self.v[i]
    }
}

impl<T: Slot> IndexMut<usize> for ScratchVec<T> {
    fn index_mut(&mut self, i: usize) -> &mut T {
        if self.v[i] == self.fill {
            self.touched.push(i as u32);
        }
        &mut self.v[i]
    }
}

impl<T: Slot> Drop for ScratchVec<T> {
    fn drop(&mut self) {
        for &i in &self.touched {
            self.v[i as usize] = self.fill;
        }
        T::give(self.fill, std::mem::take(&mut self.v));
    }
}
