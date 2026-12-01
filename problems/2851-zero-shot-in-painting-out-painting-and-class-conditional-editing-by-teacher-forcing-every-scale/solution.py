import numpy as np


def coarse_masks(fine_mask, sides):
    """Shrink a fine boolean mask to each map size with an 'any' rule."""
    fine = np.asarray(fine_mask, dtype=bool)
    if fine.ndim != 2 or fine.shape[0] != fine.shape[1]:
        raise ValueError("fine_mask must be a 2D square array.")

    n = fine.shape[0]
    masks = []
    for s in sides:
        s_int = int(s)
        if s_int <= 0 or n % s_int != 0:
            raise ValueError(f"Side size {s} must be a positive divisor of {n}.")
        block = n // s_int
        coarse = fine.reshape(s_int, block, s_int, block).any(axis=(1, 3))
        masks.append(coarse)
    return masks


def var_inpaint(model, known_maps, fine_mask, label=None):
    """Generate inside the mask scale by scale, forcing the known tokens outside it."""
    if not known_maps:
        raise ValueError("known_maps must contain at least one token map.")

    fine = np.asarray(fine_mask, dtype=bool)
    if fine.ndim != 2 or fine.shape[0] != fine.shape[1]:
        raise ValueError("fine_mask must be a 2D square array.")

    parsed_known = []
    sides = []
    prev_size = 0
    for m in known_maps:
        arr = np.asarray(m)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("Each map in known_maps must be a 2D square array.")
        s = arr.shape[0]
        if s <= prev_size:
            raise ValueError("known_maps must have strictly increasing sizes.")
        prev_size = s
        sides.append(s)
        parsed_known.append(arr)

    n = fine.shape[0]
    if sides[-1] != n:
        raise ValueError(
            f"fine_mask shape {fine.shape} does not match last map shape {(sides[-1], sides[-1])}."
        )

    masks = coarse_masks(fine, sides)

    maps = []
    generated = []
    for k, (known_k, mask_k, s_k) in enumerate(zip(parsed_known, masks, sides)):
        logits = np.asarray(model(label, maps))
        tokens = np.argmax(logits, axis=-1).reshape(s_k, s_k)
        merged = np.where(mask_k, tokens, known_k)
        maps.append(merged)
        generated.append(int(mask_k.sum()))

    return {
        "maps": maps,
        "generated": generated,
        "calls": len(parsed_known),
    }