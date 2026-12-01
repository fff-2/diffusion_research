import time

import torch


class CudaTimer:
    def __enter__(self):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.t0
