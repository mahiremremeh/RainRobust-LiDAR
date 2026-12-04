import pytest

torch = pytest.importorskip("torch")
from src.pillars import Detector
from src.pointnet import PointNet


def test_pointnet_permutation():
    model = PointNet().eval()
    p = torch.randn(2, 80, 3)
    torch.testing.assert_close(model(p), model(p[:, torch.randperm(80)]))


def test_detector_overfit_restore(tmp_path):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(
        range=[0, -4, -3, 8, 4, 2], resolution=0.25, max_points=32, max_pillars=1024
    )
    net = Detector(cfg).to(device)
    p = torch.rand(1200, 4, device=device)
    p[:, :3] = p[:, :3] * p.new_tensor([3, 1.8, 1.4]) + p.new_tensor([2, -0.9, -1])
    boxes = [[3.5, 0, -0.3, 3, 1.8, 1.4, 0]]
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    history = []
    initial = net.encoder[0].weight.detach().clone()
    for _ in range(100):
        opt.zero_grad()
        out = net(p)
        loss = net.loss(out, boxes)
        loss.backward()
        opt.step()
        history.append(loss.item())
    assert history[-1] < history[0] * 0.1
    assert not torch.equal(initial, net.encoder[0].weight)
    torch.save(net.state_dict(), tmp_path / "check.pt")
    other = Detector(cfg).to(device)
    other.load_state_dict(torch.load(tmp_path / "check.pt", weights_only=True))
    torch.testing.assert_close(other(p), net(p))
    from src.metrics import iou

    pred = net.decode(net(p))
    assert pred and iou(pred[0][0], boxes[0]) > 0.7
    print(
        dict(
            device=device,
            initial_loss=history[0],
            final_loss=history[-1],
            top_iou=iou(pred[0][0], boxes[0]),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20
            if device == "cuda"
            else None,
        )
    )
