from tinygrad import Tensor


def conv2d_loop(x, W, b):
    _, _, h, w = x.shape
    _, _, kh, kw = W.shape
    out_h = h - kh + 1
    out_w = w - kw + 1

    rows = []
    for i in range(out_h):
        cols = []
        for j in range(out_w):
            patch = x[:, :, i : i + kh, j : j + kw]  # (N, C_in, kH, kW)
            prod = patch.unsqueeze(1) * W.unsqueeze(0)  # (N, C_out, C_in, kH, kW)
            val = prod.sum(axis=(2, 3, 4))  # (N, C_out)
            if b is not None:
                val = val + b.unsqueeze(0)
            cols.append(val.unsqueeze(-1))  # (N, C_out, 1)
        row = Tensor.cat(*cols, dim=-1)  # (N, C_out, out_w)
        rows.append(row.unsqueeze(-2))  # (N, C_out, 1, out_w)

    return Tensor.cat(*rows, dim=-2)  # (N, C_out, out_h, out_w)