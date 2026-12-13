import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import runner
from pinn import (FCN, LR, N_PHYSICS, boundary_loss, column, exact, k, lambda1, lambda2,
                  physics_loss, rel_l2)

T = np.linspace(0, 1.5, 750)


def run(steps, seed):
    torch.manual_seed(seed)
    net = FCN(1, 1, 32, 3)
    t_physics = torch.linspace(0, 1, N_PHYSICS).view(-1, 1).requires_grad_(True)

    optimiser = torch.optim.Adam(net.parameters(), lr=LR)
    for i in range(steps):
        optimiser.zero_grad()
        loss1, loss2 = boundary_loss(net)
        loss3 = physics_loss(net, t_physics, 0.0, k)
        loss = loss1 + lambda1*loss2 + lambda2*loss3
        loss.backward()
        optimiser.step()

    t = column(T).requires_grad_(True)
    u = net(t)
    dudt = torch.autograd.grad(u, t, torch.ones_like(u))[0]
    x, dx = (a.detach().numpy().ravel().astype(float) for a in (u, dudt))
    energy = (dx**2 + k * x**2) / k          # divided by the true energy k/2
    inside = T <= 1
    return dict(t=T, x=x, energy=energy,
                err=rel_l2(x[inside], exact(T[inside], d=0)),
                dev_inside=np.abs(energy[inside] - 1).max(),
                dev_outside=np.abs(energy[~inside] - 1).max())


def configs(seeds):
    return [dict(seed=s) for s in seeds]


if __name__ == "__main__":
    runner.main(HERE, run, configs)
