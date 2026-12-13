import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import runner
from pinn import (FCN, LR, N_PHYSICS, T_EVAL, boundary_loss, exact, k, lambda1, lambda2, mu,
                  physics_loss, predict, rel_l2, run_lbfgs)


def run(steps, variant, seed):
    torch.manual_seed(seed)
    net = FCN(1, 1, 32, 3, torch.nn.ReLU if variant == "relu_adam" else torch.nn.Tanh)
    t_physics = torch.linspace(0, 1, N_PHYSICS).view(-1, 1).requires_grad_(True)

    def error():
        return rel_l2(predict(net, T_EVAL), exact(T_EVAL))

    hist = []       
    evals = 0      

    def loss_fn():
        nonlocal evals
        if evals % 100 == 0:
            hist.append([evals, error()])
        evals += 1
        loss1, loss2 = boundary_loss(net)
        loss3 = physics_loss(net, t_physics, mu, k)
        return loss1 + lambda1*loss2 + lambda2*loss3

    n_adam = {"tanh_lbfgs": 0, "tanh_adam_lbfgs": steps // 2}.get(variant, steps)
    optimiser = torch.optim.Adam(net.parameters(), lr=LR)
    for i in range(n_adam):
        optimiser.zero_grad()
        loss = loss_fn()
        loss.backward()
        optimiser.step()
    if n_adam < steps:
        run_lbfgs(net.parameters(), loss_fn, steps - n_adam)

    hist.append([evals, error()])
    return dict(x=predict(net, T_EVAL), err=error(), hist=np.array(hist), evals=evals)


def configs(seeds):
    return [dict(variant=v, seed=s) for s in seeds
            for v in ("tanh_adam", "relu_adam", "tanh_lbfgs", "tanh_adam_lbfgs")]


if __name__ == "__main__":
    runner.main(HERE, run, configs)
