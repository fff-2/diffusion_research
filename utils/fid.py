"""FID / IS via torch-fidelity against the built-in CIFAR-10 train statistics."""
import os

import torch
import torch_fidelity

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


class _U8(torch.utils.data.Dataset):
    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def fid_is(samples_uint8: torch.Tensor, isc=True, batch_size=500):
    m = torch_fidelity.calculate_metrics(input1=_U8(samples_uint8.cpu()), input2="cifar10-train",
                                         fid=True, isc=isc, cuda=True, batch_size=batch_size,
                                         verbose=False, cache=True, datasets_root=DATA_ROOT)
    out = {"fid": float(m["frechet_inception_distance"])}
    if isc:
        out.update(is_mean=float(m["inception_score_mean"]), is_std=float(m["inception_score_std"]))
    return out
