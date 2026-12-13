import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import pinn
import runner
from pinn import (FCN, LR, N_PHYSICS, T_EVAL, boundary_loss, column, exact, lambda1, lambda2, mu,
                  physics_loss, predict, rel_l2, run_lbfgs)


def run(steps, part, w0, lam, seed):
    torch.manual_seed(seed)
    net = FCN(1, 1, 32, 3)

    s = w0 / pinn.w0                      
    t_f = np.linspace(0, 1, round(N_PHYSICS * s))      
    t_physics = column(t_f).requires_grad_(True)
    u_true = column(exact(t_f, w0=w0))

    def loss_fn():
        if part == "direct_fit":
            return torch.mean((net(t_physics) - u_true)**2)
        loss1, loss2 = boundary_loss(net)
        loss3 = physics_loss(net, t_physics, mu, w0**2)
        return loss1 + lambda1/s**2*loss2 + lam*loss3  

    n_adam = steps // 2 if part == "lbfgs" else steps
    optimiser = torch.optim.Adam(net.parameters(), lr=LR)
    for i in range(n_adam):
        optimiser.zero_grad()
        loss = loss_fn()
        loss.backward()
        optimiser.step()
    if part == "lbfgs":
        run_lbfgs(net.parameters(), loss_fn, steps - n_adam)

    x = predict(net, T_EVAL)
    return dict(x=x, err=rel_l2(x, exact(T_EVAL, w0=w0)))


def configs(seeds):
    c = []
    for s in seeds:
        c += [dict(part="lambda", w0=20.0, lam=10.0**e, seed=s) for e in range(-8, 1)]
        for w0 in (10.0, 20.0, 40.0, 80.0):
            lam = lambda2 * (pinn.w0 / w0)**4
            c += [dict(part=t, w0=w0, lam=lam, seed=s) for t in ("freq", "direct_fit", "lbfgs")]
    return c


if __name__ == "__main__":
    runner.main(HERE, run, configs)
