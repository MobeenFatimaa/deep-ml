import numpy as np


def _build_features(states, actions):
    s = np.asarray(states, dtype=float)
    a = np.asarray(actions, dtype=float).reshape(-1)
    if s.ndim != 2 or a.shape[0] != s.shape[0]:
        raise ValueError("states must have shape (N, d) and actions must have shape (N,).")
    return np.column_stack([s, a, a ** 2])


def target_action(target_theta, next_states, noise, noise_clip, low, high):
    """Target actor output plus clipped noise, clipped to [low, high]."""
    clip_val = float(noise_clip)
    low_val = float(low)
    high_val = float(high)

    if clip_val < 0.0 or low_val > high_val:
        raise ValueError("Require noise_clip >= 0 and low <= high.")

    theta_t = np.asarray(target_theta, dtype=float).reshape(-1)
    s_next = np.asarray(next_states, dtype=float)
    eps = np.asarray(noise, dtype=float).reshape(-1)

    if s_next.ndim != 2 or s_next.shape[1] != theta_t.shape[0] or eps.shape[0] != s_next.shape[0]:
        raise ValueError("Incompatible shapes for target_theta, next_states, or noise.")

    base_actions = s_next @ theta_t
    clipped_eps = np.clip(eps, -clip_val, clip_val)
    return np.clip(base_actions + clipped_eps, low_val, high_val)


def td_target(rewards, dones, next_states, next_actions, target_w1, target_w2, gamma):
    """r + gamma (1 - done) min(Q1', Q2') at the next states and target actions."""
    r = np.asarray(rewards, dtype=float).reshape(-1)
    d = np.asarray(dones, dtype=float).reshape(-1)
    w1_t = np.asarray(target_w1, dtype=float).reshape(-1)
    w2_t = np.asarray(target_w2, dtype=float).reshape(-1)
    gamma_val = float(gamma)

    phi_next = _build_features(next_states, next_actions)
    if phi_next.shape[1] != w1_t.shape[0] or phi_next.shape[1] != w2_t.shape[0]:
        raise ValueError("Critic weights must have shape (d + 2,).")

    q1_next = phi_next @ w1_t
    q2_next = phi_next @ w2_t
    min_q = np.minimum(q1_next, q2_next)

    return r + gamma_val * (1.0 - d) * min_q


def td3_update(params, batch, noise, step, gamma=0.99, tau=0.005, lr_critic=0.05, lr_actor=0.05,
               policy_delay=2, noise_clip=0.5, low=-1.0, high=1.0):
    """One TD3 update; return a new dict with y, the six parameter arrays and actor_updated."""
    if isinstance(step, bool) or isinstance(policy_delay, bool) or step < 1 or policy_delay < 1:
        raise ValueError("step and policy_delay must be integers >= 1.")

    step_int = int(step)
    delay_int = int(policy_delay)
    gamma_val = float(gamma)
    tau_val = float(tau)
    lr_c = float(lr_critic)
    lr_a = float(lr_actor)

    theta = np.asarray(params["theta"], dtype=float).copy()
    w1 = np.asarray(params["w1"], dtype=float).copy()
    w2 = np.asarray(params["w2"], dtype=float).copy()
    target_theta = np.asarray(params["target_theta"], dtype=float).copy()
    target_w1 = np.asarray(params["target_w1"], dtype=float).copy()
    target_w2 = np.asarray(params["target_w2"], dtype=float).copy()

    states, actions, rewards, next_states, dones = batch
    states_arr = np.asarray(states, dtype=float)
    actions_arr = np.asarray(actions, dtype=float).reshape(-1)
    rewards_arr = np.asarray(rewards, dtype=float).reshape(-1)
    next_states_arr = np.asarray(next_states, dtype=float)
    dones_arr = np.asarray(dones, dtype=float).reshape(-1)

    n_batch = states_arr.shape[0]
    if n_batch == 0:
        raise ValueError("Batch must contain at least one transition.")

    next_actions = target_action(target_theta, next_states_arr, noise, noise_clip, low, high)
    y = td_target(rewards_arr, dones_arr, next_states_arr, next_actions, target_w1, target_w2, gamma_val)

    # 3. Critic regression
    phi = _build_features(states_arr, actions_arr)
    grad_w1 = (2.0 / n_batch) * (phi.T @ ((phi @ w1) - y))
    grad_w2 = (2.0 / n_batch) * (phi.T @ ((phi @ w2) - y))
    w1_new = w1 - lr_c * grad_w1
    w2_new = w2 - lr_c * grad_w2

    # 4 & 5. Delayed actor and soft target updates
    actor_updated = (step_int % delay_int == 0)
    if actor_updated:
        curr_actions = states_arr @ theta
        w1_a = w1_new[-2]
        w1_a2 = w1_new[-1]
        dq_da = w1_a + 2.0 * w1_a2 * curr_actions
        grad_theta = (states_arr.T @ dq_da) / n_batch
        theta_new = theta + lr_a * grad_theta

        target_theta_new = tau_val * theta_new + (1.0 - tau_val) * target_theta
        target_w1_new = tau_val * w1_new + (1.0 - tau_val) * target_w1
        target_w2_new = tau_val * w2_new + (1.0 - tau_val) * target_w2
    else:
        theta_new = theta
        target_theta_new = target_theta
        target_w1_new = target_w1
        target_w2_new = target_w2

    return {
        "y": y,
        "theta": theta_new,
        "w1": w1_new,
        "w2": w2_new,
        "target_theta": target_theta_new,
        "target_w1": target_w1_new,
        "target_w2": target_w2_new,
        "actor_updated": bool(actor_updated),
    }