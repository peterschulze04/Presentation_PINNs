import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import runner
from pinn import (FCN, LR, N_PHYSICS, T_EVAL, column, exact, k, lambda2, mu, physics_loss, predict,
                  rel_l2)


def run(steps, region, model, n, seed):
    torch.manual_seed(seed)
    net = FCN(1, 1, 32, 3)
    t_obs = np.linspace(0, 0.4 if region == "start" else 1.0, n)
    t_data, u_data = column(t_obs), column(exact(t_obs))
    t_physics = torch.linspace(0, 1, N_PHYSICS).view(-1, 1).requires_grad_(True)

    optimiser = torch.optim.Adam(net.parameters(), lr=LR)
    for i in range(steps):
        optimiser.zero_grad()
        loss = torch.mean((net(t_data) - u_data)**2)
        if model == "pinn":      
            loss = loss + lambda2*physics_loss(net, t_physics, mu, k) #this is the pyhsics losspart 
        loss.backward()
        optimiser.step()

    x = predict(net, T_EVAL)
    return dict(x=x, t_data=t_obs, err=rel_l2(x, exact(T_EVAL)))


def configs(seeds):
    return [dict(region=b, model=m, n=n, seed=s) for s in seeds
            for b in ("start", "full") for m in ("pinn", "nn") for n in (2, 3, 5, 10, 20)]


if __name__ == "__main__":
    runner.main(HERE, run, configs)
