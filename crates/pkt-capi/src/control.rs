//! The callbacks of a long call: C function pointers, which may be called from worker threads.

use crate::{Failure, PktStatus};
use std::ffi::{c_char, c_void};
use std::sync::Mutex;

/// The kind of a [`PktFitEvent`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PktFitEventKind {
    /// a start begins
    PKT_FIT_START_BEGUN = 0,
    /// a start has finished
    PKT_FIT_START_DONE = 1,
}

/// An event of a fit (`fit`, `fit_start`), valid during the callback. `done` of `total` starts have finished (this
/// one included for `PKT_FIT_START_DONE`). For `PKT_FIT_START_BEGUN`: `cost` is NaN, `status` null, `converged` false,
/// the counts 0.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PktFitEvent {
    pub kind: PktFitEventKind,
    pub index: usize,
    pub done: usize,
    pub total: usize,
    pub cost: f64,
    /// the start's status (`converged`, `xtol`, `limit`, ...), NUL-terminated
    pub status: *const c_char,
    pub converged: bool,
    pub residual_evals: u64,
    pub jacobian_evals: u64,
}

/// The callbacks of a long call. `progress` returns 0, or non-zero when it raised; `cancel` returns 0 (go on), 1
/// (cancel) or -1 (raised). `fit` is a fit's `progress`: one call per [`PktFitEvent`], 0 or non-zero when it
/// raised. Any pointer may be null. They are called from any thread, one call at a time per
/// thread; the caller keeps the raised exception (`user`) and rethrows it on [`PktStatus::PKT_CALLBACK`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PktControl {
    pub progress: Option<unsafe extern "C" fn(user: *mut c_void, done: usize, total: usize) -> i32>,
    pub cancel: Option<unsafe extern "C" fn(user: *mut c_void) -> i32>,
    pub user: *mut c_void,
    pub fit: Option<unsafe extern "C" fn(user: *mut c_void, event: *const PktFitEvent) -> i32>,
}

/// A [`PktControl`] and why the call ended, if a callback ended it.
pub(crate) struct Control {
    c: PktControl,
    stop: Mutex<Option<PktStatus>>,
}

// the C side promises the callbacks and `user` may be used from any thread
unsafe impl Send for Control {}
unsafe impl Sync for Control {}

impl Control {
    /// # Safety
    /// `c` is null or a valid control.
    pub unsafe fn of(c: *const PktControl) -> Control {
        let none = PktControl { progress: None, cancel: None, user: std::ptr::null_mut(), fit: None };
        Control { c: c.as_ref().copied().unwrap_or(none), stop: Mutex::new(None) }
    }

    fn end(&self, status: PktStatus) -> bool {
        self.stop.lock().unwrap().get_or_insert(status);
        false
    }

    fn ended(&self) -> bool {
        self.stop.lock().unwrap().is_some()
    }

    /// Whether the call goes on: `cancel()` asked.
    pub fn go_on(&self) -> bool {
        if self.ended() {
            return false;
        }
        match self.c.cancel {
            // not under the lock: the callback takes the GIL, and may take long
            Some(f) => match unsafe { f(self.c.user) } {
                0 => true,
                1 => self.end(PktStatus::PKT_CANCELLED),
                _ => self.end(PktStatus::PKT_CALLBACK),
            },
            None => true,
        }
    }

    /// `progress(done, total)`; whether the call goes on.
    pub fn progress(&self, done: usize, total: usize) -> bool {
        if self.ended() {
            return false;
        }
        match self.c.progress {
            Some(f) if unsafe { f(self.c.user, done, total) } != 0 => self.end(PktStatus::PKT_CALLBACK),
            _ => true,
        }
    }

    /// `fit(event)`; whether the call goes on.
    pub fn fit_event(&self, event: &PktFitEvent) -> bool {
        if self.ended() {
            return false;
        }
        match self.c.fit {
            Some(f) if unsafe { f(self.c.user, event) } != 0 => self.end(PktStatus::PKT_CALLBACK),
            _ => true,
        }
    }

    /// The failure of a callback that raised, if one did.
    pub fn raised(&self) -> Result<(), Failure> {
        match *self.stop.lock().unwrap() {
            Some(PktStatus::PKT_CALLBACK) => Err(Failure(PktStatus::PKT_CALLBACK, "a callback raised".into())),
            _ => Ok(()),
        }
    }

    /// The failure of a call that ended without a result: the callback's, or `Cancelled`.
    pub fn failure(&self) -> Failure {
        match self.raised() {
            Err(e) => e,
            Ok(()) => Failure(PktStatus::PKT_CANCELLED, "cancelled".into()),
        }
    }
}
