use crate::cuda::CudaStream;
use std::ffi::{c_int, c_void};

extern "C" {
    pub fn glimmer_engram_graft(
        residual: *mut c_void,
        e_rows: *const c_void,
        w_val: *const c_void,
        w_key: *const c_void,
        norm_e: *const c_void,
        norm_h: *const c_void,
        norm_k: *const c_void,
        gate_bias: f32,
        gamma: f32,
        tau: f32,
        inv_sqrt_d: f32,
        alpha: f32,
        m: c_int,
        stream: CudaStream,
    );
}
