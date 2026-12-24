import triton
import triton.language as tl

@triton.jit
def _fused_q_kv_rmsnorm_kernel(
    q_ptr,
    q_out_ptr,
    q_weight_ptr,
    q_in_stride,
    q_out_stride,
    kv_ptr,
    kv_out_ptr,
    kv_weight_ptr,
    kv_in_stride,
    kv_out_stride,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
):
    # num_tokens goes on grid-x (max 2**31 - 1); task goes on grid-y.
    # CUDA's grid-y/z are capped at 65535, so putting num_tokens there crashes
    # the launch at max-num-batched-tokens >= 65536 with "invalid argument".
    # int64: q_in_stride can be ~24K (128 heads × 192) and overflows int32
    # past num_tokens ~87K under large chunked prefill.
    token_idx = tl.program_id(0).to(tl.int64)
    pid_task = tl.program_id(1)

    if pid_task == 0:
        SIZE = Q_SIZE
        row_in = q_ptr + token_idx * q_in_stride
        weight_ptr = q_weight_ptr
        row_out = q_out_ptr + token_idx * q_out_stride
    else:
        SIZE = KV_SIZE
        row_in = kv_ptr + token_idx * kv_in_stride
        weight_ptr = kv_weight_ptr
        row_out = kv_out_ptr + token_idx * kv_out_stride

    # RMSNorm in fp32 throughout — matches csrc/layernorm_kernels.cu's
    # `(scalar_t)(x * s_variance * w)` and DeepseekV4's compressor kernel, which
    # keep x, rrms, and w all in fp32 and perform a single cast at store.
    # Each grid-y task used to run at BLOCK_SIZE = next_power_of_2(max(Q_SIZE, KV_SIZE)),
    # so the KV task (512 values) paid for a 4096-wide load/reduce and masked 3584 lanes
    # to zero. Give each task its own width. Both branches keep their own locals so no
    # tensor is live across the branch (triton rejects mismatched branch types).
    if pid_task == 0:
        qb = tl.arange(0, Q_BLOCK)
        qmask = qb < Q_SIZE
        qx = tl.load(row_in + qb, mask=qmask, other=0.0).to(tl.float32)
        qvar = tl.sum(qx * qx, axis=0) / Q_SIZE
        qrrms = tl.rsqrt(qvar + eps)
        qw = tl.load(weight_ptr + qb, mask=qmask, other=0.0).to(tl.float32)
        qy = qx * qrrms * qw
        tl.store(row_out + qb, qy.to(row_out.dtype.element_ty), mask=qmask)
    else:
        kb = tl.arange(0, KV_BLOCK)
        kmask = kb < KV_SIZE
        kx = tl.load(row_in + kb, mask=kmask, other=0.0).to(tl.float32)
        kvar = tl.sum(kx * kx, axis=0) / KV_SIZE
        krrms = tl.rsqrt(kvar + eps)
        kw = tl.load(weight_ptr + kb, mask=kmask, other=0.0).to(tl.float32)
        ky = kx * krrms * kw
        tl.store(row_out + kb, ky.to(row_out.dtype.element_ty), mask=kmask)


