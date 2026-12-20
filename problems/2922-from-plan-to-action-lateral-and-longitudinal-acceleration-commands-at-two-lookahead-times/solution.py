import math


def plan_value_at(times, values, t_query):
    """Interpolate a plan series at t_query using linear interpolation."""
    t_list = [float(t) for t in times]
    v_list = [float(v) for v in values]

    if len(t_list) != len(v_list) or len(t_list) < 2:
        raise ValueError("times and values must have the same length and at least 2 entries.")

    if not all(math.isfinite(t) for t in t_list) or not all(math.isfinite(v) for v in v_list):
        raise ValueError("times and values must contain finite numbers.")

    t_q = float(t_query)
    if not math.isfinite(t_q):
        raise ValueError("t_query must be finite.")

    if t_list[0] != 0.0:
        raise ValueError("times[0] must be 0.")

    for i in range(1, len(t_list)):
        if t_list[i] <= t_list[i - 1]:
            raise ValueError("times must be strictly increasing.")

    if t_q < 0.0 or t_q > t_list[-1]:
        raise ValueError("t_query must be within [0, times[-1]].")

    if t_q == t_list[0]:
        return v_list[0]
    if t_q == t_list[-1]:
        return v_list[-1]

    for i in range(len(t_list) - 1):
        t0, t1 = t_list[i], t_list[i + 1]
        if t0 <= t_q <= t1:
            if t_q == t0:
                return v_list[i]
            if t_q == t1:
                return v_list[i + 1]
            alpha = (t_q - t0) / (t1 - t0)
            return v_list[i] + alpha * (v_list[i + 1] - v_list[i])

    raise ValueError("Unable to interpolate t_query.")


def lateral_accel(times, headings, v_star, omega0, T_s):
    """Compute lateral acceleration command rounded to 4 decimals."""
    if T_s <= 0:
        raise ValueError("T_s must be positive.")

    psi_0 = plan_value_at(times, headings, 0.0)
    psi_Ts = plan_value_at(times, headings, T_s)
    delta_psi = psi_Ts - psi_0

    a_lat = float(v_star) * (2.0 * delta_psi / float(T_s) - float(omega0))
    return round(a_lat, 4)


def longitudinal_accel(times, speeds, a0, T_a):
    """Compute longitudinal acceleration command rounded to 4 decimals."""
    if T_a <= 0:
        raise ValueError("T_a must be positive.")

    v_0 = plan_value_at(times, speeds, 0.0)
    v_Ta = plan_value_at(times, speeds, T_a)
    delta_v = v_Ta - v_0

    a_long = 2.0 * delta_v / float(T_a) - float(a0)
    return round(a_long, 4)


def plan_to_action(plan, T_s, T_a):
    """Convert a plan dict into (a_lat, a_long) commands."""
    times = plan["t"]
    v_star = float(plan["speed"][0])
    omega0 = float(plan["yaw_rate"][0])
    a0 = float(plan["accel"][0])

    a_lat = lateral_accel(times, plan["heading"], v_star, omega0, T_s)
    a_long = longitudinal_accel(times, plan["speed"], a0, T_a)
    return (a_lat, a_long)