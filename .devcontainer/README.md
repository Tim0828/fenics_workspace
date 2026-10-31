# Environment

One image definition (`Dockerfile`) serves two purposes:

| Use | Built by | PyTorch |
|---|---|---|
| Local development in VS Code | `devcontainer.json` | CPU (`TORCH_INDEX=cpu`) |
| Training on the remote machine | `../compose.yaml` | CUDA (`TORCH_INDEX=cu126`) |

Both start from the supplied FEniCS image `docker.io/steinkfstoter/adt` and add
the same PyTorch version (2.14.1) plus `../requirements.txt`. Code and data are never baked into the
image; the repository is mounted at `/app`.

## Adding packages

`/dolfinx-env` is root-owned and the container has no `sudo`, so `pip install`
inside a running container does not work. Instead:

1. Add the pinned package to `../requirements.txt`.
2. Local: *Dev Containers: Rebuild Container*. Remote: `docker compose build`.

## Remote training

Prerequisites on the remote machine: Docker with the Compose plugin, an NVIDIA
driver supporting CUDA 12.6 or newer, and the NVIDIA Container Toolkit. Check with:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

Then:

```bash
git clone <repo-url> pinn && cd pinn
docker compose build
docker compose run --rm train python -c "import torch; print(torch.cuda.is_available())"
docker compose run --rm train python <training script> <args>
```

For long runs, start them detached (`docker compose run -d ...`) or inside
`tmux`, so they survive a dropped connection.

The `CUDA Version` shown by `nvidia-smi` is the newest CUDA the driver
supports and must be at least the wheel's CUDA version. The remote machine
(Quadro RTX 4000, driver 572.61) reports 12.8, which is why `cu126` is used:
it is the newest index that has torch 2.14.1 and runs on that driver (`cu128`
stops at torch 2.11, `cu130`/`cu132` need a newer driver). To use another
combination, override both variables, e.g.
`TORCH_INDEX=cu128 TORCH_VERSION=2.11.0 docker compose build`, and set the same
`TORCH_VERSION` in `Dockerfile` so local and remote match. Available versions
per index are listed at `https://download.pytorch.org/whl/<index>/torch/`.

The container runs as user `ubuntu` (uid 1000). If the remote account has a
different uid, files written to the mounted repository will be owned by uid
1000; add `user: "<uid>:<gid>"` to the service in `compose.yaml` if that is a
problem.

## Pinning the base image

The base tag `latest` can change. Once the environment works, pin it by digest
(see the comment at the top of `Dockerfile`) so local and remote builds use the
identical FEniCS stack.
