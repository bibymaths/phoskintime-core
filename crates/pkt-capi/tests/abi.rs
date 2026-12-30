//! The C ABI as a C caller uses it: misuse, a call and its value tree, and the callbacks of a long call.

use pkt_capi::*;
use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering};

const MODEL: &str = r#"{"format":"phoskintime-core-model/1","id":"decay","source":{"invented":"crates/pkt-capi/tests"},
"constants":[{"id":"k","value":0.5}],"discrete":[],"states":[{"id":"A","initial":1.0}],"assignments":[],
"initial_assignments":[],"reactions":[{"id":"r","rate":["*","k","A"],"stoichiometry":[["A",-1]]}],"rate_rules":[],
"events":[],"observables":[],"breakpoints":[]}"#;

fn error() -> String {
    unsafe { CStr::from_ptr(pkt_last_error()) }.to_string_lossy().into_owned()
}

fn model() -> *mut PktModel {
    let mut m = std::ptr::null_mut();
    assert_eq!(unsafe { pkt_model_from_json(MODEL.as_ptr(), MODEL.len(), &mut m) }, PktStatus::PKT_OK, "{}", error());
    m
}

#[test]
fn misuse_is_an_error() {
    unsafe {
        let mut m = std::ptr::null_mut();
        assert_eq!(pkt_model_from_json(std::ptr::null(), 3, &mut m), PktStatus::PKT_INPUT);
        assert!(m.is_null());
        assert_eq!(pkt_model_from_json(b"{}".as_ptr(), 2, std::ptr::null_mut()), PktStatus::PKT_INPUT);
        let mut out = std::ptr::null_mut();
        let name = c"state_ids".as_ptr();
        let none = std::ptr::null();
        assert_eq!(pkt_model_call(std::ptr::null(), name, none, std::ptr::null(), &mut out), PktStatus::PKT_INPUT);
        assert_eq!(pkt_function_call(c"nope".as_ptr(), none, std::ptr::null(), &mut out), PktStatus::PKT_INPUT);
        assert!(error().contains("nope") && out.is_null());
        pkt_model_free(std::ptr::null_mut());
        pkt_problem_free(std::ptr::null_mut());
        pkt_value_free(std::ptr::null_mut());
    }
}

#[test]
fn a_call_and_its_value() {
    let m = model();
    unsafe {
        let mut out = std::ptr::null_mut();
        let name = c"state_ids".as_ptr();
        let status = pkt_model_call(m, name, std::ptr::null(), std::ptr::null(), &mut out);
        assert_eq!(status, PktStatus::PKT_OK, "{}", error());
        assert_eq!(pkt_value_kind(out), PktKind::PKT_LIST);
        assert_eq!(pkt_value_len(out), 1);
        let mut len = 0;
        let p = pkt_value_get_str(pkt_value_item(out, 0), &mut len);
        assert_eq!(std::slice::from_raw_parts(p.cast::<u8>(), len), b"A");
        assert!(pkt_value_item(out, 1).is_null());
        pkt_value_free(out);
        pkt_model_free(m);
    }
}

unsafe extern "C" fn cancel_after_one(user: *mut c_void) -> i32 {
    (*user.cast::<AtomicUsize>()).fetch_add(1, Ordering::SeqCst).min(1) as i32
}

unsafe extern "C" fn raising(_: *mut c_void) -> i32 {
    -1
}

fn key(s: &str) -> *mut PktValue {
    unsafe { pkt_value_str(s.as_ptr(), s.len()) }
}

/// `steady_state` with a `cancel` callback: its status.
fn steady(cancel: unsafe extern "C" fn(*mut c_void) -> i32) -> PktStatus {
    let m = model();
    let mut calls = AtomicUsize::new(1);
    let control = PktControl { progress: None, cancel: Some(cancel), user: (&mut calls as *mut AtomicUsize).cast(), fit: None };
    unsafe {
        let args = pkt_value_dict();
        pkt_value_set(args, key("t0"), pkt_value_float(0.0));
        pkt_value_set(args, key("tol"), pkt_value_float(1e-8));
        let mut out = std::ptr::null_mut();
        let status = pkt_model_call(m, c"steady_state".as_ptr(), args, &control, &mut out);
        assert!(out.is_null());
        pkt_value_free(args);
        pkt_model_free(m);
        status
    }
}

#[test]
fn callbacks_end_a_call() {
    assert_eq!(steady(cancel_after_one), PktStatus::PKT_CANCELLED);
    assert_eq!(steady(raising), PktStatus::PKT_CALLBACK);
}
