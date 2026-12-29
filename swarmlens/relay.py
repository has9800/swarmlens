"""An offline, trained one-bit relay task. No external model or data required."""

import hashlib
from itertools import product
from pathlib import Path

import torch

WEIGHTS = Path(__file__).parent / "assets" / "relay.safetensors"


def fingerprint(path=WEIGHTS):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_model():
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    cfg = HookedTransformerConfig(
        n_layers=2,
        d_model=32,
        n_heads=4,
        d_head=8,
        d_mlp=64,
        n_ctx=5,
        d_vocab=12,
        act_fn="relu",
        seed=87,
        device="cpu",
    )
    return HookedTransformer(cfg)


def load_model(device="cpu"):
    from safetensors.torch import load_file

    model = make_model()
    model.load_state_dict(load_file(str(WEIGHTS)), strict=True)
    if str(device) != "cpu":
        model.to(device)
    return model.eval()


def cases():
    ids = torch.tensor(
        [[marker, a, b, c, 2] for marker in range(4, 12) for a, b, c in product(range(2), repeat=3)]
    )
    return ids, ids[:, 1:4].amax(dim=1)


def train(path=WEIGHTS, epochs=100):
    """Train on the entire 64-row truth table. This is a calibration task."""
    from safetensors.torch import save_file

    torch.set_num_threads(1)
    model = make_model().train()
    x, y = cases()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    for _ in range(epochs):
        optim.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x)[:, -1], y)
        loss.backward()
        optim.step()
    with torch.inference_mode():
        scores = model.eval()(x)[:, -1]
        correct = int((scores.argmax(-1) == y).sum())
        margin = (scores[:, 1] - scores[:, 0]).abs().min().item()
    if correct != len(y):
        raise RuntimeError(f"Did not learn the task ({correct}/{len(y)})")
    path = Path(path)
    save_file(
        {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}, str(path)
    )
    return {
        "correct": correct,
        "cases": len(y),
        "min_margin": margin,
        "weights_sha256": fingerprint(path),
    }


def parents(ids, n):
    # Node j reads from floor(j/2) and floor((j+n)/2), for any n >= 2.
    return torch.stack((ids // 2, (ids + n) // 2), dim=-1)


def inputs(ids, round_no, previous, n, pulse):
    links = parents(ids, n)
    if previous is None:
        links.fill_(-1)
        inbox = torch.zeros_like(links)
    else:
        inbox = previous[links]
    marker = 4 + ((ids * 5 + 1) % 8)
    signal = ((ids == pulse) & (round_no == 2)).long()
    ids_in = torch.stack((marker, inbox[:, 0], inbox[:, 1], signal, torch.full_like(ids, 2)), dim=1)
    return ids_in, links


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(train(args.out))
