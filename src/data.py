from pathlib import Path
import pickle
import torch
import torchvision

DATA = Path(__file__).resolve().parents[1] / "data"
MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)


def load(device):
    """CIFAR-100: fine labels (100) are the training target; coarse labels (20 superclasses) are used only for evaluation."""
    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = torchvision.datasets.CIFAR100(DATA, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)
        x = ((x - MEAN) / STD).to(device)
        y = torch.tensor(ds.targets).to(device)
        out[split] = (x, y)
    with open(DATA / "cifar-100-python" / "train", "rb") as f:
        raw = pickle.load(f, encoding="latin1")
    cmap = torch.zeros(100, dtype=torch.long)
    for fine, coarse in zip(raw["fine_labels"], raw["coarse_labels"]):
        cmap[fine] = coarse
    out["cmap"] = cmap.to(device)
    return out


def augment(x, gen):
    """Random crop (reflect-pad 4) + horizontal flip, on GPU."""
    b = x.shape[0]
    flip = torch.rand(b, device=x.device, generator=gen) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    j = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    idx = torch.arange(32, device=x.device)
    rows = (i.view(-1, 1) + idx).view(b, 1, 32, 1).expand(b, 3, 32, 40)
    xp = xp.gather(2, rows)
    cols = (j.view(-1, 1) + idx).view(b, 1, 1, 32).expand(b, 3, 32, 32)
    return xp.gather(3, cols)
