//! The callbacks of a long call: C function pointers, which may be called from worker threads.

use crate::{Failure, PktStatus};
use std::ffi::c_void;
use std::sync::Mutex;

/// The callbacks of a long call. `progress` returns 0, or non-zero when it raised; `cancel` returns 0 (go on), 1
/// (cancel) or -1 (raised). Either pointer may be null. They are called from any thread, one call at a time per
/// thread; the caller keeps the raised exception (`user`) and rethrows it on [`PktStatus::PKT_CALLBACK`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PktControl {
    pub progress: Option<unsafe extern "C" fn(user: *mut c_void, done: usize, total: usize) -> i32>,
    pub cancel: Option<unsafe extern "C" fn(user: *mut c_void) -> i32>,
    pub user: *mut c_void,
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
        let none = PktControl { progress: None, cancel: None, user: std::ptr::null_mut() };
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
