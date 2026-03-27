"""
EvolveGCN-O: Evolving Graph Convolutional Networks with GRU for Dynamic Graphs

Key idea:
    Instead of a fixed GCN weight matrix W, we evolve it over time:

        W_t = GRU(W_{t-1})

Then apply a standard GCN at each time step:

        H_t = A_hat @ X_t @ W_t
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# GCN layer: H = D^{-1/2} A D^{-1/2} X W
# ---------------------------------------------------------------------------

def gcn_conv(adj: torch.Tensor, x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    deg = adj.sum(dim=1).clamp(min=1)
    d_inv_sqrt = deg.pow(-0.5)
    norm = d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)
    return F.relu(norm @ x @ W)


# ---------------------------------------------------------------------------
# EvolveGCN-O layer
# ---------------------------------------------------------------------------

class EvolveGCNLayer(nn.Module):
    """
    One EvolveGCN-O layer:
        - evolves W over time using a GRU
        - applies GCN at each step
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.gru = nn.GRUCell(out_channels, out_channels)

        self.W = nn.Parameter(torch.empty(in_channels, out_channels))
        nn.init.xavier_uniform_(self.W)

    def forward(self, snapshots):
        W = self.W
        outputs = []

        for adj, x in snapshots:
            adj = adj + torch.eye(adj.size(0), device=adj.device)

            # evolve weights
            W = self.gru(W, W)

            # GCN step
            h = gcn_conv(adj, x, W)
            outputs.append(h)

        return outputs


# ---------------------------------------------------------------------------
# Full model (stacked layers)
# ---------------------------------------------------------------------------

class EvolveGCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
    ):
        super().__init__()

        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]

        self.layers = nn.ModuleList([
            EvolveGCNLayer(dims[i], dims[i + 1])
            for i in range(num_layers)
        ])

    def forward(self, snapshots):
        current = snapshots

        for layer in self.layers:
            embeddings = layer(current)
            current = [(adj, h) for (adj, _), h in zip(current, embeddings)]

        return embeddings


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    torch.manual_seed(0)

    T = 5
    N = 10
    F_in = 8   

    snapshots = []
    for _ in range(T):
        adj = (torch.rand(N, N) > 0.7).float()
        adj = (adj + adj.T).clamp(0, 1)
        x = torch.randn(N, F_in)
        snapshots.append((adj, x))

    model = EvolveGCN(
        in_channels=F_in,
        hidden_channels=16,
        out_channels=32,
        num_layers=2,
    )

    outputs = model(snapshots)

    print(f"{T} snapshots → {len(outputs)} embeddings, shape {outputs[0].shape}")

    clf = nn.Linear(32, 2)
    logits = clf(outputs[-1])
    labels = torch.randint(0, 2, (N,))
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    print(f"Loss = {loss.item():.4f} ✓")