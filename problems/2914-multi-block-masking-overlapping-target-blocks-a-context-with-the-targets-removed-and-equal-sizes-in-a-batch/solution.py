import numpy as np


# ---- provided (the patch indices of a rectangle: do not change)
def rect_indices(grid_h, grid_w, rect):
    """Sorted row-major patch indices of rect = (top, left, h, w); ValueError if it is empty or leaves the grid."""
    top, left, h, w = (int(v) for v in rect)
    if h < 1 or w < 1 or top < 0 or left < 0 or top + h > grid_h or left + w > grid_w:
        raise ValueError("the rectangle must be non-empty and lie inside the grid")
    return [r * grid_w + c for r in range(top, top + h) for c in range(left, left + w)]
# ---- end provided


def multiblock_masks(grid_h, grid_w, context_rect, target_rects):
    """Return (context, targets): target index lists and the context block with every target patch removed."""
    context_all = rect_indices(grid_h, grid_w, context_rect)
    targets = [rect_indices(grid_h, grid_w, rect) for rect in target_rects]

    target_union = {idx for block in targets for idx in block}
    context = [int(idx) for idx in context_all if idx not in target_union]
    return context, targets


def mask_map(grid_h, grid_w, context, targets):
    """Return grid_h strings: 'C' context, a digit for the number of target blocks, '.' neither."""
    num_patches = grid_h * grid_w
    target_counts = [0] * num_patches

    for block in targets:
        for idx in np.asarray(block, dtype=int).tolist():
            if 0 <= idx < num_patches:
                target_counts[idx] += 1

    context_set = set()
    for idx in np.asarray(context, dtype=int).tolist():
        if 0 <= idx < num_patches:
            if target_counts[idx] > 0:
                raise ValueError(f"Patch {idx} appears in both context and targets.")
            context_set.add(idx)

    rows = []
    for r in range(grid_h):
        chars = []
        row_offset = r * grid_w
        for c in range(grid_w):
            idx = row_offset + c
            if idx in context_set:
                chars.append("C")
            elif target_counts[idx] > 0:
                chars.append(str(target_counts[idx]))
            else:
                chars.append(".")
        rows.append("".join(chars))
    return rows


def collate_masks(batch):
    """Cut every mask to the shortest in the batch; return arrays of shape (B, n_ctx) and (B, M, n_tgt)."""
    if not batch:
        raise ValueError("batch must be non-empty.")

    expected_m = len(batch[0][1])
    if expected_m == 0:
        raise ValueError("Each image must have at least one target block.")

    ctx_rows = []
    tgt_rows = []
    n_ctx = None
    n_tgt = None

    for ctx, tgts in batch:
        if len(tgts) != expected_m:
            raise ValueError("All images in the batch must have the same number of target blocks.")

        ctx_arr = np.asarray(ctx, dtype=int)
        ctx_len = int(ctx_arr.shape[0])
        n_ctx = ctx_len if n_ctx is None else min(n_ctx, ctx_len)
        ctx_rows.append(ctx_arr)

        img_tgts = []
        for block in tgts:
            block_arr = np.asarray(block, dtype=int)
            block_len = int(block_arr.shape[0])
            n_tgt = block_len if n_tgt is None else min(n_tgt, block_len)
            img_tgts.append(block_arr)
        tgt_rows.append(img_tgts)

    ctx_out = np.stack([row[:n_ctx] for row in ctx_rows], axis=0)
    tgt_out = np.stack(
        [[block[:n_tgt] for block in img_tgts] for img_tgts in tgt_rows],
        axis=0,
    )
    return ctx_out, tgt_out