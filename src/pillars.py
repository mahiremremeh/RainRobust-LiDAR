"""Compact PointPillars variant with a centre-based single-class 3D box head."""

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .metrics import nms


class Detector(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.bounds = cfg["range"]
        self.cell = cfg["resolution"]
        self.cap = cfg["max_pillars"]
        self.point_cap = cfg["max_points"]
        if (
            self.cell <= 0
            or len(self.bounds) != 6
            or any(a >= b for a, b in zip(self.bounds[:3], self.bounds[3:]))
        ):
            raise ValueError("Expected ordered 3D bounds and positive resolution")
        self.nx = round((self.bounds[3] - self.bounds[0]) / self.cell)
        self.ny = round((self.bounds[4] - self.bounds[1]) / self.cell)
        if min(self.cap, self.point_cap, self.cell) <= 0 or self.nx % 4 or self.ny % 4:
            raise ValueError("Invalid pillar grid")
        self.encoder = nn.Sequential(nn.Linear(9, 32), nn.LayerNorm(32), nn.ReLU())
        self.stage1 = self.block(32, 32, 2)
        self.stage2 = self.block(32, 48, 2)
        self.fuse = self.block(80, 48, 1)
        self.head = nn.Conv2d(48, 9, 1)
        nn.init.constant_(self.head.bias[0:1], -3.0)

    @staticmethod
    def block(a, b, stride):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, stride, 1, bias=False),
            nn.GroupNorm(8, b),
            nn.ReLU(),
            nn.Conv2d(b, b, 3, 1, 1, bias=False),
            nn.GroupNorm(8, b),
            nn.ReLU(),
        )

    def forward(self, p):
        lo = p.new_tensor(self.bounds[:3])
        hi = p.new_tensor(self.bounds[3:])
        p = p[((p[:, :3] >= lo) & (p[:, :3] < hi)).all(1)]
        grid = p.new_zeros((self.ny * self.nx, 32))
        if len(p):
            xy = ((p[:, :2] - lo[:2]) / self.cell).long()
            key = xy[:, 1] * self.nx + xy[:, 0]
            order = key.argsort(stable=True)
            ids, counts = torch.unique_consecutive(key[order], return_counts=True)
            group = torch.repeat_interleave(
                torch.arange(len(ids), device=p.device), counts
            )
            start = torch.repeat_interleave(counts.cumsum(0) - counts, counts)
            keep = (torch.arange(len(p), device=p.device) - start < self.point_cap) & (
                group < self.cap
            )
            group = group[keep]
            chosen = order[keep]
            p = p[chosen]
            ids = ids[: self.cap]
            xyz = p[:, :3]
            sums = p.new_zeros((len(ids), 3)).index_add_(0, group, xyz)
            means = sums / counts[: len(ids), None].clamp_max(self.point_cap)
            delta = xyz[:, :2] - (lo[:2] + (xy[chosen] + 0.5) * self.cell)
            encoded = self.encoder(torch.cat((p, xyz - means[group], delta), 1))
            pooled = p.new_zeros((len(ids), 32)).scatter_reduce(
                0, group[:, None].expand_as(encoded), encoded, "amax"
            )
            grid = grid.index_copy(0, ids, pooled)
        bev = grid.T.reshape(1, 32, self.ny, self.nx)
        fine = self.stage1(bev)
        coarse = F.interpolate(self.stage2(fine), size=fine.shape[-2:], mode="nearest")
        return self.head(self.fuse(torch.cat((fine, coarse), 1)))[0]

    def loss(self, out, boxes):
        heat = torch.zeros_like(out[0])
        residual = []
        locations = []
        for x, y, z, length, w, h, yaw in boxes:
            gx = (x - self.bounds[0]) / (2 * self.cell)
            gy = (y - self.bounds[1]) / (2 * self.cell)
            ix, iy = math.floor(gx), math.floor(gy)
            if not (0 <= ix < self.nx // 2 and 0 <= iy < self.ny // 2):
                continue
            if (iy, ix) in locations:
                continue
            heat[iy, ix] = 1
            locations.append((iy, ix))
            residual.append(
                [
                    gx - ix,
                    gy - iy,
                    z,
                    math.log(length),
                    math.log(w),
                    math.log(h),
                    math.sin(yaw),
                    math.cos(yaw),
                ]
            )
        logits = out[0]
        pr = logits.sigmoid()
        weight = torch.where(heat.bool(), (1 - pr) ** 2, pr**2)
        cls = (
            F.binary_cross_entropy_with_logits(logits, heat, reduction="none") * weight
        ).sum() / max(1, len(locations))
        if not locations:
            return cls
        iy, ix = zip(*locations)
        reg = F.smooth_l1_loss(out[1:, list(iy), list(ix)].T, out.new_tensor(residual))
        return cls + 4 * reg

    @torch.no_grad()
    def decode(self, out, threshold=0.03, limit=80):
        prob = out[:1].sigmoid()
        maxima = F.max_pool2d(prob, 3, 1, 1)
        scores = (prob * (prob == maxima)).flatten()
        confidence, indices = scores.topk(min(limit, scores.numel()))
        valid = confidence >= threshold
        iy = indices[valid] // prob.shape[-1]
        ix = indices[valid] % prob.shape[-1]
        raw = out[1:, iy, ix].T.cpu().numpy()
        pred = []
        for v, i, j, s in zip(
            raw, ix.tolist(), iy.tolist(), confidence[valid].tolist()
        ):
            box = [
                self.bounds[0] + (i + float(v[0])) * 2 * self.cell,
                self.bounds[1] + (j + float(v[1])) * 2 * self.cell,
                float(v[2]),
                *np.exp(np.clip(v[3:6], -3, 3)).tolist(),
                math.atan2(v[6], v[7]),
            ]
            pred.append((box, s))
        return nms(pred)
