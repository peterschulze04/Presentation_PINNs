import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import runner
from pinn import (FCN, LR, T_EVAL, boundary_loss, column, exact, k, lambda1, lambda2, lhs, mu,
                  physics_loss, predict, rel_l2)


def run(steps, points, nf, seed):
    torch.manual_seed(seed)
    net = FCN(1, 1, 32, 3)

    t_f = np.linspace(0, 1, nf) if points == "uniform" else lhs(nf, np.random.default_rng(seed))
    t_physics = column(t_f).requires_grad_(True)

    optimiser = torch.optim.Adam(net.parameters(), lr=LR)
    for i in range(steps):
        optimiser.zero_grad()
        loss1, loss2 = boundary_loss(net)
        loss3 = physics_loss(net, t_physics, mu, k)
        loss = loss1 + lambda1*loss2 + lambda2*loss3
        loss.backward()
        optimiser.step()

    x = predict(net, T_EVAL)
    t_fine = column(T_EVAL).requires_grad_(True)
    return dict(x=x, t_phys=t_f, err=rel_l2(x, exact(T_EVAL)),
                res_train=physics_loss(net, t_physics, mu, k).item(),
                res_test=physics_loss(net, t_fine, mu, k).item())


def configs(seeds):
    return [dict(points=p, nf=nf, seed=s) for s in seeds
            for p in ("uniform", "lhs") for nf in (5, 10, 15, 20, 30, 60, 120)]


if __name__ == "__main__":
    runner.main(HERE, run, configs)
