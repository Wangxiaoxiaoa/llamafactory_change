import os
import time

import torch
import torch.distributed as dist


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")

    x = torch.ones((1024,), device=f"cuda:{local_rank}") * (rank + 1)
    expected = world_size * (world_size + 1) / 2
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(20):
        x.fill_(rank + 1)
        dist.all_reduce(x)
    torch.cuda.synchronize()
    elapsed = time.time() - start

    ok = torch.allclose(x[0], torch.tensor(expected, device=x.device))
    if rank == 0:
        print(f"nccl_smoke ok={bool(ok)} elapsed={elapsed:.3f}s world_size={world_size}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
