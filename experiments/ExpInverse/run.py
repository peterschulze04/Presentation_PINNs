import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import runner
from pinn import (FCN, LR, N_PHYSICS, T_EVAL, column, exact, k, lambda2, lhs, physics_loss,
                  predict, w0)
from pinn import mu as MU      


def make_data(n, noise, seed):
    rng = np.random.default_rng(seed)
    t = lhs(n, rng)
    return t, exact(t) + noise * exact(T_EVAL).std() * rng.standard_normal(n)


def formula(p, t):
    mu, A, B = p
    w = np.sqrt(k - mu**2 / 4)
    return np.exp(-mu / 2 * t) * (A * np.cos(w * t) + B * np.sin(w * t))


def fit_classic(t, x):
    lim = 1.9 * w0      
    return least_squares(lambda p: formula(p, t) - x, [0.0, 0.0, 0.0],
                         bounds=([-lim, -np.inf, -np.inf], [lim, np.inf, np.inf])).x


def run(steps, n, noise, seed):
    torch.manual_seed(seed)
    net = FCN(1, 1, 32, 3)
    t_d, x_d = make_data(n, noise, seed)
    t_obs, u_obs = column(t_d), column(x_d)
    t_physics = torch.linspace(0, 1, N_PHYSICS).view(-1, 1).requires_grad_(True)
    mu = torch.nn.Parameter(torch.zeros(1, requires_grad=True))
    mus = []
    optimiser = torch.optim.Adam(list(net.parameters())+[mu], lr=LR)
    for i in range(steps):
        if i % 100 == 0:
            mus.append([i, mu.item()])
        optimiser.zero_grad()
        loss = torch.mean((net(t_obs) - u_obs)**2) + lambda2*physics_loss(net, t_physics, mu, k)
        loss.backward()
        optimiser.step()
    mus.append([steps, mu.item()])
    p = fit_classic(t_d, x_d)
    return dict(x=predict(net, T_EVAL), t_data=t_d, x_data=x_d, hist=np.array(mus),
                mu=mu.item(), err=abs(mu.item() - MU) / MU,
                mu_ls=p[0], err_ls=abs(p[0] - MU) / MU, x_ls=formula(p, T_EVAL))


def configs(seeds):
    return [dict(n=n, noise=z, seed=s) for s in seeds
            for n in (10, 40) for z in (0.0, 0.01, 0.05, 0.1, 0.2, 0.5)]


if __name__ == "__main__":
    runner.main(HERE, run, configs)
