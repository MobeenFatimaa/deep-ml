import math


def _validate_inputs(logp, old_logp, ref_logp, advantages):
    g = len(logp)
    if not (len(old_logp) == g and len(ref_logp) == g and len(advantages) == g):
        raise ValueError("All four inputs must have the same number of outputs.")

    for i in range(g):
        n_tok = len(logp[i])
        if n_tok == 0:
            raise ValueError(f"Output {i} has no tokens.")
        if not (
            len(old_logp[i]) == n_tok
            and len(ref_logp[i]) == n_tok
            and len(advantages[i]) == n_tok
        ):
            raise ValueError(f"Output {i} has mismatched token list lengths.")


def grpo_token_terms(logp, old_logp, ref_logp, advantages, eps, beta=0.04):
    """Return per-token GRPO objective terms inside the braces for each output."""
    _validate_inputs(logp, old_logp, ref_logp, advantages)

    low = 1.0 - eps
    high = 1.0 + eps
    all_terms = []

    for lp_seq, old_seq, ref_seq, adv_seq in zip(logp, old_logp, ref_logp, advantages):
        out_terms = []
        for lp, old_lp, ref_lp, adv in zip(lp_seq, old_seq, ref_seq, adv_seq):
            rho = math.exp(lp - old_lp)
            clipped_rho = min(max(rho, low), high)
            surrogate = min(rho * adv, clipped_rho * adv)

            log_ratio_ref_pi = ref_lp - lp
            kl = math.exp(log_ratio_ref_pi) - log_ratio_ref_pi - 1.0

            out_terms.append(surrogate - beta * kl)
        all_terms.append(out_terms)

    return all_terms


def grpo_objective(logp, old_logp, ref_logp, advantages, eps, beta=0.04):
    """Return J_GRPO averaged across tokens per output and then across outputs."""
    terms = grpo_token_terms(logp, old_logp, ref_logp, advantages, eps, beta=beta)
    per_output_means = [sum(tok_terms) / len(tok_terms) for tok_terms in terms]
    return float(sum(per_output_means) / len(per_output_means))