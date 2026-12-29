"""Resolve an individual trace and replay it with a controlled change."""

import numpy as np

from .store import load_npz, manifest, shard_path, span


def resolve(root, r, agent):
    m = manifest(root)
    if not 1 <= r <= m["rounds"] or not 0 <= agent < m["agents"]:
        raise ValueError("Unknown trace ID")
    w = m["world"]
    rank = agent % w
    i = agent // w
    data = load_npz(shard_path(root, rank, r))
    if data["ids"][i] != agent:
        raise ValueError("Wrong row for agent")
    info = {"span": span(r, agent), "model_id": m["model_id"], "rank": rank, "layers": m["layers"]}
    info.update({k: v[i].tolist() for k, v in data.items()})
    info["upstream"] = [span(r - 1, p) for p in info["parents"] if p >= 0]
    return info


def raw_trace(root, r, agent):
    """Read retained raw tensors by agent and round. No inference or interpolation."""
    e = resolve(root, r, agent)
    if not e["kept"]:
        raise ValueError(
            "Only a summary is stored for this decision. Use replay for a fresh forward pass."
        )
    m = manifest(root)
    z = load_npz(shard_path(root, e["rank"], r, True))
    ids = np.flatnonzero(z["index"] == agent // m["world"])
    if len(ids) != 1:
        raise ValueError("Missing raw row")
    return {k: z[k][ids[0]] for k in ("residual", "z")}


def replay(root, r, agent, layer=None, head=None, feature=None, value=0.0, model=None, model_id=None):
    """Verify baseline against the trace before allowing an intervention."""
    import torch

    from . import relay
    from .backends import TransformerLensBackend

    m = manifest(root)
    e = resolve(root, r, agent)
    if model is None:
        if m["experiment"]["kind"] != "relay" or m["model_id"] != "relay-" + relay.fingerprint():
            raise ValueError(
                "Checkpoint mismatch. For custom models supply model and model_id via Python."
            )
        model = relay.load_model()
    elif not model_id or m["model_id"] != model_id:
        raise ValueError("Wrong model revision")
    adapter = TransformerLensBackend(model, m["layers"])
    tokens = torch.tensor([e["tokens"]], device=next(model.parameters()).device)
    observed, raw = adapter.capture(tokens, raw_limit=int(e["kept"]))

    def check(x, y, label):
        if not np.allclose(x.detach().cpu().numpy(), y, atol=3e-5, rtol=2e-4):
            raise ValueError("Replay mismatch in " + label)

    for k in ("residual", "heads", "output", "score"):
        check(observed[k][0], e[k], k)
    if e["kept"]:
        z = raw_trace(root, r, agent)
        for k in ("z", "residual"):
            check(raw[k][0], z[k], "raw " + k)
    result = dict(
        span=e["span"],
        baseline_verified=True,
        raw_verified=e["kept"],
        original_output=e["output"],
        original_logit=e["score"],
    )
    if head is None and feature is None:
        return result
    if layer is None:
        layer = m["layers"][-1]
    alt = adapter.intervene(tokens, layer, head=head, feature=feature, value=value)
    delta = alt[0, e["output"]] - e["score"]
    result.update(
        layer=layer,
        head=head,
        feature=feature,
        patch_value=value if feature is not None else None,
        new_output=int(alt.argmax(-1).item()),
        original_token_logit_delta=float(delta.item()),
    )
    if head is not None and m["probe_heads"]:
        j = m["layers"].index(layer)
        check(delta, e["delta"][j][head], "precomputed head effect")
        check(alt.argmax(-1)[0], e["alternative"][j][head], "precomputed output")
        result["probe_verified"] = True
    return result
