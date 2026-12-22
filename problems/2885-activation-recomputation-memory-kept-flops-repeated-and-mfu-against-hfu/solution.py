def activation_terms(model):
    """Dict with per_token_bytes, per_pair_bytes and total_bytes of the activation memory estimate."""
    required_keys = ("num_layers", "seq", "bs", "hidden", "n_heads")
    for key in required_keys:
        if key not in model or int(model[key]) < 1:
            raise ValueError(f"{key} must be an integer >= 1")

    L = int(model["num_layers"])
    seq = int(model["seq"])
    bs = int(model["bs"])
    h = int(model["hidden"])
    n_heads = int(model["n_heads"])

    per_token_bytes = 34 * L * seq * bs * h
    per_pair_bytes = 5 * L * bs * n_heads * seq * seq
    total_bytes = per_token_bytes + per_pair_bytes

    return {
        "per_token_bytes": per_token_bytes,
        "per_pair_bytes": per_pair_bytes,
        "total_bytes": total_bytes,
    }


def recomputation_plan(model, layer, strategy):
    """Dict with activation_bytes, memory_saved and recomputed_flops for 'none', 'selective' or 'full'."""
    terms = activation_terms(model)
    if strategy not in ("none", "selective", "full"):
        raise ValueError("strategy must be 'none', 'selective', or 'full'")

    L = int(model["num_layers"])
    total_bytes = terms["total_bytes"]
    layer_bytes = total_bytes // L

    attn_act_bytes = int(layer["attn_act_bytes"])
    boundary_bytes = int(layer["boundary_bytes"])
    fwd_flops = int(layer["fwd_flops"])
    attn_fwd_flops = int(layer["attn_fwd_flops"])

    if attn_act_bytes < 0 or attn_act_bytes > layer_bytes:
        raise ValueError("attn_act_bytes must be between 0 and per-layer activation bytes")
    if boundary_bytes < 0 or boundary_bytes > layer_bytes:
        raise ValueError("boundary_bytes must be between 0 and per-layer activation bytes")
    if fwd_flops < 0 or attn_fwd_flops < 0 or attn_fwd_flops > fwd_flops:
        raise ValueError("invalid layer FLOP counts")

    if strategy == "none":
        activation_bytes = total_bytes
        recomputed_flops = 0
    elif strategy == "selective":
        activation_bytes = L * (layer_bytes - attn_act_bytes)
        recomputed_flops = L * attn_fwd_flops
    else:  # strategy == "full"
        activation_bytes = L * boundary_bytes
        recomputed_flops = L * fwd_flops

    memory_saved = round((total_bytes - activation_bytes) / total_bytes, 4)

    return {
        "activation_bytes": int(activation_bytes),
        "memory_saved": float(memory_saved),
        "recomputed_flops": int(recomputed_flops),
    }


def utilization(fwd_flops, bwd_flops, recomputed_flops, step_seconds, peak_flops_per_second):
    """Dict with model_flops, hardware_flops, mfu and hfu."""
    if step_seconds <= 0 or peak_flops_per_second <= 0:
        raise ValueError("step_seconds and peak_flops_per_second must be positive")
    if fwd_flops < 0 or bwd_flops < 0 or recomputed_flops < 0:
        raise ValueError("FLOP counts must be non-negative")

    model_flops = fwd_flops + bwd_flops
    hardware_flops = model_flops + recomputed_flops

    mfu = round((model_flops / step_seconds) / peak_flops_per_second, 4)
    hfu = round((hardware_flops / step_seconds) / peak_flops_per_second, 4)

    return {
        "model_flops": model_flops,
        "hardware_flops": hardware_flops,
        "mfu": mfu,
        "hfu": hfu,
    }