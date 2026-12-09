import torch
import triton
import triton.language as tl


@triton.jit
def selective_scan_kernel(
    u_ptr,
    delta_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    y_ptr,
    L,
    ED,
    N,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    d = tl.program_id(1)

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    A_row = tl.load(A_ptr + d * N + n_offs, mask=n_mask, other=0.0)
    d_skip = tl.load(D_ptr + d)
    h = tl.zeros([BLOCK_N], dtype=tl.float32)

    for t in range(0, L):
        bd_offset = (b * L + t) * ED + d
        bn_base = (b * L + t) * N

        u_t = tl.load(u_ptr + bd_offset)
        dt_t = tl.load(delta_ptr + bd_offset)

        B_t = tl.load(B_ptr + bn_base + n_offs, mask=n_mask, other=0.0)
        C_t = tl.load(C_ptr + bn_base + n_offs, mask=n_mask, other=0.0)

        h = tl.exp(dt_t * A_row) * h + dt_t * u_t * B_t
        y_t = tl.sum(C_t * h, axis=0) + d_skip * u_t

        tl.store(y_ptr + bd_offset, y_t)


def selective_scan_triton(u, delta, A, B, C, D) -> torch.Tensor:
    u_c = u.contiguous()
    delta_c = delta.contiguous()
    A_c = A.contiguous()
    B_c = B.contiguous()
    C_c = C.contiguous()
    D_c = D.contiguous()

    batch, L, ED = u_c.shape
    N = A_c.shape[1]
    BLOCK_N = triton.next_power_of_2(N)

    y = torch.empty((batch, L, ED), device=u_c.device, dtype=torch.float32)

    selective_scan_kernel[(batch, ED)](
        u_c,
        delta_c,
        A_c,
        B_c,
        C_c,
        D_c,
        y,
        L,
        ED,
        N,
        BLOCK_N=BLOCK_N,
    )
    return y