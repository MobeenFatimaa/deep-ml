import numpy as np


def plan_parallelism(model, cluster, global_batch):
    """Enumerate tensor x pipeline x data parallel sizes and ZeRO stages; rank the plans that fit."""
    P = model["params"]
    L = model["layers"]
    H = model["hidden"]
    S = model["seq_len"]
    b = model["micro_batch"]
    w = model["bytes_weight"]
    g = model["bytes_grad"]
    o = model["bytes_optim"]
    c = model["act_coeff"]

    N = cluster["gpus"]
    G = cluster["gpus_per_node"]
    mem_limit = cluster["memory_gb"] * 1e9
    intra_bw = cluster["intra_bw"]
    inter_bw = cluster["inter_bw"]
    peak_flops = cluster["peak_flops"]
    efficiency = cluster["efficiency"]

    B = global_batch
    A = 2 * S * b * H

    plans = []
    rejected = []

    for tp in range(1, N + 1):
        if N % tp != 0:
            continue
        rem_after_tp = N // tp
        for pp in range(1, rem_after_tp + 1):
            if rem_after_tp % pp != 0:
                continue
            dp = rem_after_tp // pp
            zeros = [0] if dp == 1 else [0, 1, 2, 3]

            for zero in zeros:
                reason = None

                if G % tp != 0:
                    reason = "tp_across_nodes"
                elif H % tp != 0:
                    reason = "tp_hidden"
                elif L % pp != 0:
                    reason = "pp_layers"
                elif B % (dp * b) != 0:
                    reason = "batch"

                if reason is not None:
                    rejected.append({
                        "tp": tp,
                        "pp": pp,
                        "dp": dp,
                        "zero": zero,
                        "reason": reason,
                    })
                    continue

                m = B // (dp * b)
                psi = P / (tp * pp)

                if zero == 0:
                    state_bytes = (w + g + o) * psi
                elif zero == 1:
                    state_bytes = (w + g + o / dp) * psi
                elif zero == 2:
                    state_bytes = (w + (g + o) / dp) * psi
                else:  # zero == 3
                    state_bytes = ((w + g + o) * psi) / dp

                act_bytes = c * S * b * (H / tp) * (L / pp) * min(pp, m)
                mem_bytes = state_bytes + act_bytes

                if mem_bytes > mem_limit:
                    rejected.append({
                        "tp": tp,
                        "pp": pp,
                        "dp": dp,
                        "zero": zero,
                        "reason": "memory",
                    })
                    continue

                t_compute = (
                    (6 * P * B * S)
                    / (N * peak_flops * efficiency)
                    * ((m + pp - 1) / m)
                )

                if tp == 1:
                    t_tp = 0.0
                else:
                    t_tp = (
                        4
                        * (L / pp)
                        * m
                        * (2 * (tp - 1) / tp)
                        * A
                        / intra_bw
                    )

                if pp == 1:
                    t_pp = 0.0
                else:
                    beta_pp = intra_bw if (N <= G or G % (tp * pp) == 0) else inter_bw
                    t_pp = (2 * m * A) / beta_pp

                k = 3 if zero == 3 else 2
                beta_dp = intra_bw if N <= G else inter_bw
                t_dp = k * ((dp - 1) / dp) * (g * psi) / beta_dp

                step_time_raw = t_compute + t_tp + t_pp + t_dp

                plans.append({
                    "tp": tp,
                    "pp": pp,
                    "dp": dp,
                    "zero": zero,
                    "memory_gb": round(float(mem_bytes / 1e9), 4),
                    "step_time": round(float(step_time_raw), 4),
                })

    plans.sort(
        key=lambda x: (
            x["step_time"],
            x["memory_gb"],
            x["tp"],
            x["pp"],
            x["zero"],
        )
    )

    best = plans[0] if plans else None
    return {
        "best": best,
        "plans": plans,
        "rejected": rejected,
    }