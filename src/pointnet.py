"""Lightweight PointNet classification experiment on independently sampled shapes."""

import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def shapes(n, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 128, 3, generator=gen)
    y = torch.arange(n) % 2
    x = x / x.norm(dim=2, keepdim=True).clamp_min(1e-8)
    x[y == 1, :, 0] *= 2
    x[y == 1, :, 1] *= 0.55
    return TensorDataset(x, y)


class PointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU()
        )
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.head(self.shared(x).amax(dim=1))


def train(path, epochs=8, seed=17):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PointNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    train_set = DataLoader(shapes(256, seed), batch_size=16, shuffle=True)
    val = DataLoader(shapes(96, seed + 1), batch_size=16)
    for epoch in range(epochs):
        model.train()
        for x, y in train_set:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            hits = sum(
                (model(x.to(device)).argmax(1).cpu() == y).sum().item() for x, y in val
            )
        print(
            f"{epoch + 1} loss_last_batch={loss.item():.5f} val_accuracy={hits / 96:.4f}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epochs), path
    )
    restored = PointNet().to(device)
    restored.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)["model"]
    )
    sample = val.dataset.tensors[0][:1].to(device)
    torch.testing.assert_close(restored(sample), model(sample))
    print("device", device, "checkpoint verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/pointnet.pt"))
    train(parser.parse_args().output)
