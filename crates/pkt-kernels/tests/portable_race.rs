//! `force_portable` while other threads query `has_avx2`: the calling thread's next `has_avx2` follows the switch it
//! set (an answer worked out from an older switch on another thread must not replace it). In its own test binary:
//! the switch is process-wide. A guard of the contract, not a reproduction: the interleaving it is about (another
//! thread's first query storing an answer of the old switch between two instructions) did not occur here on the
//! code before the fix in 5 million switches with 8 querying threads, three runs; the fix rests on the argument in
//! `lanes::force_portable` and `use_avx2_slow` (the cache written only over 0 or by `force_portable`).
use pkt_kernels::lanes;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[test]
fn a_switch_is_seen_by_its_own_thread_while_others_query() {
    lanes::force_portable(false);
    let cpu = lanes::has_avx2();
    let stop = Arc::new(AtomicBool::new(false));
    let others: Vec<_> = (0..4)
        .map(|_| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    n += u64::from(std::hint::black_box(lanes::has_avx2()));
                }
                n
            })
        })
        .collect();
    let mut wrong = 0usize;
    for i in 0..200_000 {
        let on = i % 2 == 0;
        lanes::force_portable(on);
        if lanes::has_avx2() != (cpu && !on) {
            wrong += 1;
        }
    }
    stop.store(true, Ordering::Relaxed);
    for t in others {
        t.join().unwrap();
    }
    lanes::force_portable(false);
    assert_eq!(wrong, 0, "{wrong} of 200000 switches not seen by the thread that set them (CPU AVX2: {cpu})");
}
