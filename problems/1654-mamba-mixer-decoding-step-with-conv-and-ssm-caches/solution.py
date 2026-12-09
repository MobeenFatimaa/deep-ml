import numpy as np


def _silu(v: np.ndarray) -> np.ndarray:
    return v / (1.0 + np.exp(-v))


def _softplus(v: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, v)


def _shapes_from_weights(W: dict) -> tuple[int, int, int, int, int]:
    two_ed, D = W["in_proj"].shape
    ED = two_ed // 2
    _, K = W["conv_w"].shape
    _, N = W["A_log"].shape
    _, R = W["dt_proj_w"].shape
    return D, ED, N, K, R


def empty_cache(W: dict) -> tuple[np.ndarray, np.ndarray]:
    """Zero caches: conv_state (ED, K-1), ssm_state (ED, N)."""
    _, ED, N, K, _ = _shapes_from_weights(W)
    dtype = W["conv_w"].dtype
    conv_state = np.zeros((ED, max(0, K - 1)), dtype=dtype)
    ssm_state = np.zeros((ED, N), dtype=dtype)
    return conv_state, ssm_state


def mamba_step(
    u: np.ndarray,
    W: dict,
    conv_state: np.ndarray,
    ssm_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Process one token u (D,). Return (out (D,), new_conv_state, new_ssm_state)."""
    _, ED, N, K, R = _shapes_from_weights(W)
    u = np.asarray(u)

    # 1. Input projection: [x; z] = W_in @ u
    xz = W["in_proj"] @ u
    x = xz[:ED]
    z = xz[ED:]

    # 2. Causal depthwise conv over [conv_state, x] + SiLU
    if K > 1:
        window = np.concatenate([conv_state, x[:, None]], axis=1)
        new_conv_state = np.concatenate([conv_state[:, 1:], x[:, None]], axis=1)
    else:
        window = x[:, None]
        new_conv_state = np.zeros((ED, 0), dtype=x.dtype)

    xc = np.sum(W["conv_w"] * window, axis=1) + W["conv_b"]
    xa = _silu(xc)

    # 3. Low-rank dt, B, C projection and delta
    proj = W["x_proj"] @ xa
    dt_low = proj[:R]
    B = proj[R : R + N]
    C = proj[R + N : R + 2 * N]

    dt_pre = W["dt_proj_w"] @ dt_low + W["dt_proj_b"]
    delta = _softplus(dt_pre)

    # 4. SSM recurrence
    A = -np.exp(W["A_log"])
    dA = np.exp(delta[:, None] * A)
    dB_x = delta[:, None] * B[None, :] * xa[:, None]
    new_ssm_state = dA * ssm_state + dB_x

    # 5. State output, skip connection, SiLU gate on z, and output projection
    y = new_ssm_state @ C + W["D"] * xa
    y = y * _silu(z)
    out = W["out_proj"] @ y

    return out, new_conv_state, new_ssm_state


def mamba_forward(U: np.ndarray, W: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sequence mode over U (L, D) from empty caches. Return (Y (L, D), conv_state, ssm_state)."""
    U = np.asarray(U)
    L, D = U.shape
    conv_state, ssm_state = empty_cache(W)

    outputs = np.empty((L, D), dtype=W["out_proj"].dtype)
    for t in range(L):
        out_t, conv_state, ssm_state = mamba_step(U[t], W, conv_state, ssm_state)
        outputs[t] = out_t

    return outputs, conv_state, ssm_state