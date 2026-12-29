"""An example synchronous ring with one input from a neighbor per round."""

from pathlib import Path

import torch

from swarmlens import relay
from swarmlens.analysis import report
from swarmlens.replay import replay
from swarmlens.store import TraceSession


def ring(model, revision, out):
    """Adapt this token layout to your model's vocabulary. It must be in eval mode."""
    n = 8
    session = TraceSession(
        out,
        model,
        model_id=revision,
        agents=n,
        rounds=4,
        layers=[0, 1],
        batch_size=4,
        raw_bytes=64 * 1024,
    )
    ids = torch.arange(n)
    previous = None
    for _ in range(4):
        # The ring uses a single incoming edge, unlike the two-input trial.
        if previous is None:
            parents = torch.full((n, 1), -1)
            messages = torch.zeros_like(ids)
            pulse = (ids == 0).long()
        else:
            parents = ((ids - 1) % n).unsqueeze(1)
            messages = previous[parents[:, 0]]
            pulse = torch.zeros_like(ids)
        inputs = torch.stack(
            [ids + 4, messages, torch.zeros_like(ids), pulse, torch.full_like(ids, 2)], dim=1
        )
        previous = session.step(inputs, parents)
        print(previous.tolist())
    session.finish()
    report(out)
    print(replay(out, 2, 1, model=model, model_id=revision, layer=1, head=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    ring(relay.load_model(), "ring-" + relay.fingerprint(), Path("runs/ring"))
