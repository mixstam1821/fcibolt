import numpy as np
import torch

from fcibolt.metrics import Acc, best_threshold, bootstrap, reliability, scores
from fcibolt.model import UNet, load, save


def test_unet_shapes_and_normalisation(tmp_path):
    m = UNet(5, base=8, depth=3, mean=[1, 2, 3, 4, 5], std=[2, 2, 2, 2, 2], channel_names=list("abcde"))
    x = torch.randn(2, 5, 64, 48)
    assert m(x).shape == (2, 1, 64, 48)
    p = m.predict(torch.randn(1, 5, 37, 51))                 # any size: padded internally
    assert p.shape == (1, 1, 37, 51) and float(p.min()) >= 0 and float(p.max()) <= 1
    save(m, tmp_path / "m.pt", experiment={"a": 1})
    m2, ck = load(tmp_path / "m.pt")
    assert torch.equal(m2.mean, m.mean) and ck["experiment"] == {"a": 1} and m2.channel_names == list("abcde")
    m.eval()
    assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_unet_learns_a_simple_rule():
    """Sanity: the network can learn 'lightning where it is cold and cooling' on toy data."""
    torch.manual_seed(0)
    m = UNet(2, base=8, depth=2)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(150):
        x = torch.rand(8, 2, 32, 32)
        y = ((x[:, :1] < 0.3) & (x[:, 1:] > 0.5)).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.2


def test_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(1)
    y = rng.random(200000) < 0.03
    p = np.clip(0.03 + 0.5 * y * rng.random(y.size) + 0.1 * rng.random(y.size), 0, 1)
    a = Acc()
    for k, d in enumerate(("d1", "d2", "d3", "d4")):
        sl = slice(k * 50000, (k + 1) * 50000)
        a.add(d, p[sl], y[sl], y[sl] & (rng.random(50000) < 0.3), 0.03)
    s = scores(a.total(), 0.3)
    assert abs(s["ap"] - average_precision_score(y, p)) < 0.01
    assert abs(s["auc"] - roc_auc_score(y, p)) < 0.005
    assert abs(s["brier"] - np.mean((p - y) ** 2)) < 1e-9
    tp = ((p >= 0.3) & y).sum(); fp = ((p >= 0.3) & ~y).sum(); fn = (~(p >= 0.3) & y).sum()
    assert abs(s["csi"] - tp / (tp + fp + fn)) < 0.01
    th, csi = best_threshold(a.total())
    assert csi >= s["csi"] - 1e-9
    r = reliability(a.total())
    assert len(r["observed"]) == 10
    b = bootstrap({"m": a, "ref": a}, {"m": 0.3, "ref": 0.3}, B=50, ref="ref")
    lo, hi = b["m"]["ap"]
    assert lo <= s["ap"] <= hi and b["_diff_vs_ref"]["m"]["ap"] == [0.0, 0.0]
    a2 = Acc.from_dict(a.to_dict())
    assert scores(a2.total(), 0.3) == s
