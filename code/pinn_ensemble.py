"""Deep ensembles of randomly initialized PINNs (Zou, Wang, Karniadakis 2025), batched.

All E networks are trained simultaneously with batched weight tensors; each network
sees its own copy of the collocation points so that autograd derivatives are per network."""
import time
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


class Ensemble(torch.nn.Module):
    def __init__(self, E, width=50, depth=2, init="normal", scale=1.0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dims = [1] + [width] * depth + [1]
        self.W = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for a, b in zip(dims[:-1], dims[1:]):
            if init == "uniform":
                W = (torch.rand(E, a, b, generator=g) * 2 - 1) * scale
                bb = (torch.rand(E, 1, b, generator=g) * 2 - 1) * scale
            else:
                W = torch.randn(E, a, b, generator=g) * scale * np.sqrt(1.0 / a)
                bb = torch.randn(E, 1, b, generator=g) * scale
            self.W.append(torch.nn.Parameter(W))
            self.b.append(torch.nn.Parameter(bb))

    def forward(self, x):            # x: (E, P, 1)
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.bmm(h, W) + b
            if i < len(self.W) - 1:
                h = torch.tanh(h)
        return h[..., 0]


def train_ensemble(residual, x_col, a, b, ua, ub, E=200, iters=3000, lr=1e-3, seed=0, init="normal", scale=1.0,
                   width=50, log_every=1000):
    """residual(x, u, ux, uxx) -> pointwise residual; hard BCs u = lin(x) + (x-a)(b-x) NN(x)."""
    net = Ensemble(E, width=width, init=init, scale=scale, seed=seed)
    P = len(x_col)
    X = torch.tensor(x_col)[None, :, None].repeat(E, 1, 1).requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lin = lambda x: ua + (ub - ua) * (x - a) / (b - a)
    t0 = time.time()
    hist = []
    for it in range(iters):
        u = lin(X[..., 0]) + (X[..., 0] - a) * (b - X[..., 0]) * net(X)
        ux = torch.autograd.grad(u.sum(), X, create_graph=True)[0][..., 0]
        uxx = torch.autograd.grad(ux.sum(), X, create_graph=True)[0][..., 0]
        r = residual(X[..., 0], u, ux, uxx)
        loss_each = (r ** 2).mean(1)
        loss = loss_each.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % log_every == 0:
            hist.append(loss_each.detach().numpy().copy())
    train_time = time.time() - t0

    def evaluate(xg):
        with torch.no_grad():
            Xg = torch.tensor(xg)[None, :, None].repeat(E, 1, 1)
            return (lin(Xg[..., 0]) + (Xg[..., 0] - a) * (b - Xg[..., 0]) * net(Xg)).numpy()
    return evaluate, loss_each.detach().numpy(), train_time, hist
