import torch
import torch.nn as nn


class LatticeTransformer(nn.Module):
    def __init__(self, n, V, d, n_heads, n_layers, n_iters, seed=0):
        super().__init__()
        torch.manual_seed(seed)

        self.n = n
        self.V = V
        self.n_iters = n_iters

        self.inp = nn.Linear(V, d)
        self.row_emb = nn.Parameter(torch.randn(n, d) * 0.02)
        self.col_emb = nn.Parameter(torch.randn(n, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))

        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d,
                nhead=n_heads,
                dim_feedforward=4 * d,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d)
        self.cand_head = nn.Linear(d, V)
        self.cls_head = nn.Linear(d, 1)

    def embed(self, x):
        B = x.shape[0]
        x_float = x.to(dtype=self.inp.weight.dtype)

        # (B, n, n, d) with 2D positional embeddings in row-major order
        pos_2d = self.row_emb[:, None, :] + self.col_emb[None, :, :]
        cell_tokens = self.inp(x_float) + pos_2d.unsqueeze(0)
        cell_tokens = cell_tokens.reshape(B, self.n * self.n, -1)

        cls_tokens = self.cls.expand(B, -1, -1)
        return torch.cat([cls_tokens, cell_tokens], dim=1)

    def forward(self, x):
        B = x.shape[0]
        e = self.embed(x)
        h = torch.zeros_like(e)

        b_list = []
        c_list = []

        for _ in range(self.n_iters):
            h = h + e
            for layer in self.layers:
                h = layer(h)

            normed = self.norm(h)
            cls_out = normed[:, 0, :]
            cell_out = normed[:, 1:, :].reshape(B, self.n, self.n, -1)

            cand_logits = self.cand_head(cell_out)
            conflict_logits = self.cls_head(cls_out).squeeze(-1)

            b_list.append(cand_logits)
            c_list.append(conflict_logits)

        b_iters = torch.stack(b_list, dim=0)
        c_iters = torch.stack(c_list, dim=0)
        return b_iters, c_iters