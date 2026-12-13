"""based on Moseleys code from
https://github.com/benmoseley/harmonic-oscillator-pinn-workshop
"""
import numpy as np
import torch
import torch.nn as nn

# mosleley´s parameters from Task1
d, w0 = 2, 20
mu, k = 2*d, w0**2
lambda1, lambda2 = 1e-1, 1e-4      
LR = 1e-3
STEPS = 15000

# mosleley´s intial setup
def exact_solution(d, w0, t):
    "Defines the analytical solution to the under-damped harmonic oscillator problem above."
    assert d < w0
    w = np.sqrt(w0**2-d**2)
    phi = np.arctan(-d/w)
    A = 1/(2*np.cos(phi))
    cos = torch.cos(phi+w*t)
    exp = torch.exp(-d*t)
    u = exp*2*A*cos
    return u


class FCN(nn.Module):
    "Defines a standard fully-connected network in PyTorch"

    def __init__(self, N_INPUT, N_OUTPUT, N_HIDDEN, N_LAYERS, activation=nn.Tanh):  # NEW: activation can be chosen
        super().__init__()
        self.fcs = nn.Sequential(*[
                        nn.Linear(N_INPUT, N_HIDDEN),
                        activation()])
        self.fch = nn.Sequential(*[
                        nn.Sequential(*[
                            nn.Linear(N_HIDDEN, N_HIDDEN),
                            activation()]) for _ in range(N_LAYERS-1)])
        self.fce = nn.Linear(N_HIDDEN, N_OUTPUT)

    def forward(self, x):
        x = self.fcs(x)
        x = self.fch(x)
        x = self.fce(x)
        return x

# based on Task1, but as functions and with allow_unused=True for d2udt2, since it is needed for the ReLU experiment
def boundary_loss(pinn):
    t_boundary = torch.tensor(0.).view(-1,1).requires_grad_(True)
    u = pinn(t_boundary)
    loss1 = (torch.squeeze(u) - 1)**2
    dudt = torch.autograd.grad(u, t_boundary, torch.ones_like(u), create_graph=True)[0]
    loss2 = (torch.squeeze(dudt) - 0)**2
    return loss1, loss2


def physics_loss(pinn, t_physics, mu, k):
    u = pinn(t_physics)
    dudt = torch.autograd.grad(u, t_physics, torch.ones_like(u), create_graph=True)[0]
    d2udt2 = torch.autograd.grad(dudt, t_physics, torch.ones_like(dudt), create_graph=True,
                                 allow_unused=True)[0]
    if d2udt2 is None:
        d2udt2 = torch.zeros_like(u)
    return torch.mean((d2udt2 + mu*dudt + k*u)**2)


# not from Moseley: evaluation, sampling, L-BFGS, partly based on Raissi
N_PHYSICS = 60                    # collocation points (Moseley: 30)
T_EVAL = np.linspace(0, 1, 500)   # evaluation grid: much finer than the training points


def column(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32).view(-1, 1)


def exact(t, d=d, w0=w0):
    return exact_solution(d, w0, torch.as_tensor(t, dtype=torch.float64)).numpy()


def predict(net, t):
    with torch.no_grad():
        return net(column(t)).numpy().ravel().astype(float)


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


def lhs(n, rng):
    return (np.arange(n) + rng.random(n)) / n


def run_lbfgs(params, loss_fn, max_eval):
    optimiser = torch.optim.LBFGS(params, max_iter=max_eval, max_eval=max_eval, history_size=50,
                                  tolerance_grad=1e-10, tolerance_change=1e-14,
                                  line_search_fn="strong_wolfe")

    def closure():      
        optimiser.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    optimiser.step(closure)
