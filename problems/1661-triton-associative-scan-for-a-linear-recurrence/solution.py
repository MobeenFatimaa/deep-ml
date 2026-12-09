import torch
import triton
import triton.language as tl


@triton.jit
def linear_combine(a1, b1, a2, b2):
    return a1 * a2, a2 * b1 + b2


@triton.jit
def linear_recurrence_kernel(
    a_ptr,
    b_ptr,
    h0_ptr,
    h_ptr,
    L,
    stride_ar,
    stride_al,
    stride_br,
    stride_bl,
    stride_hr,
    stride_hl,
    HAS_H0: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_L)
    mask = offs < L

    a_vals = tl.load(a_ptr + row * stride_ar + offs * stride_al, mask=mask, other=1.0)
    b_vals = tl.load(b_ptr + row * stride_br + offs * stride_bl, mask=mask, other=0.0)

    if HAS_H0:
        h0_val = tl.load(h0_ptr + row)
        a0 = tl.load(a_ptr + row * stride_ar)
        b0 = tl.load(b_ptr + row * stride_br)
        b_vals = tl.where(offs == 0, a0 * h0_val + b0, b_vals)

    _, h_vals = tl.associative_scan((a_vals, b_vals), axis=0, combine_fn=linear_combine)

    tl.store(h_ptr + row * stride_hr + offs * stride_hl, h_vals, mask=mask)


def linear_recurrence_triton(a, b, h0=None) -> torch.Tensor:
    rows, L = a.shape
    BLOCK_L = triton.next_power_of_2(L)

    h = torch.empty((rows, L), device=a.device, dtype=torch.float32)

    has_h0 = h0 is not None
    if has_h0:
        h0_arg = h0.contiguous().to(torch.float32)
    else:
        h0_arg = a

    linear_recurrence_kernel[(rows,)](
        a,
        b,
        h0_arg,
        h,
        L,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        h.stride(0),
        h.stride(1),
        HAS_H0=has_h0,
        BLOCK_L=BLOCK_L,
        num_warps=8,
    )
    return h