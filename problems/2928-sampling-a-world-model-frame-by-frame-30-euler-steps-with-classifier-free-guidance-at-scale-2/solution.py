import numpy as np


def guided_velocity(v_cond, v_uncond, scale):
    """Classifier-free guidance: v_uncond + scale * (v_cond - v_uncond)."""
    vc = np.asarray(v_cond, dtype=float)
    vu = np.asarray(v_uncond, dtype=float)
    s = float(scale)
    return vu + s * (vc - vu)


def sample_frame(noise, model, context, num_steps=30, scale=2.0):
    """Euler steps from t = 1 to t = 0 with guided velocities. Return (latent, number of model calls)."""
    if isinstance(num_steps, bool) or num_steps < 1:
        raise ValueError("num_steps must be an integer >= 1.")

    n_steps = int(num_steps)
    s = float(scale)
    dt_step = 1.0 / n_steps
    x = np.asarray(noise, dtype=float).copy()
    passes = 0

    for k in range(n_steps):
        t = float(1.0 - k / n_steps)
        ctx_copy = list(context) if context is not None else None
        v_cond = np.asarray(model(x, t, ctx_copy), dtype=float)
        passes += 1

        if s == 1.0:
            v_guided = v_cond
        else:
            v_uncond = np.asarray(model(x, t, None), dtype=float)
            passes += 1
            v_guided = guided_velocity(v_cond, v_uncond, s)

        x = x - dt_step * v_guided

    return x, int(passes)


def rollout(context_frames, noises, model, num_steps=30, scale=2.0, window=None):
    """Generate one frame per noise, each conditioned on earlier frames. Return (frames, total model calls)."""
    if window is not None and (isinstance(window, bool) or window < 1):
        raise ValueError("window must be None or an integer >= 1.")

    win = int(window) if window is not None else None
    history = [np.asarray(f, dtype=float).copy() for f in (context_frames or [])]
    frames = []
    total_passes = 0

    for eps in noises:
        ctx = list(history)
        if win is not None:
            ctx = ctx[-win:]

        frame, passes = sample_frame(eps, model, ctx, num_steps=num_steps, scale=scale)
        frames.append(frame)
        history.append(frame)
        total_passes += passes

    return frames, int(total_passes)