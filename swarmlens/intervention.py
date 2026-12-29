"""Paired TransformerLens interventions on the relay's actual message channel."""

import torch

from . import relay


def _readout(logits):
    return logits[:, -1].argmax(-1), logits[:, -1, 1] - logits[:, -1, 0]


def _apply(model, tokens, name, head, donor):
    def replace(z, hook):
        updated = z.clone()
        updated[:, -1, head, :] = 0 if donor is None else donor[:, -1, head, :]
        return updated

    return model.run_with_hooks(tokens, fwd_hooks=[(name, replace)])


@torch.inference_mode()
def screen(model, case, layer=1, head=1):
    """Compare quiet-donor, self-donor and zero interventions on matched signal inputs.

    Test every marker and every head, so the chosen example is interpretable in context.
    The two input batches differ only at the external signal token.
    """
    if not 0 <= layer < model.cfg.n_layers or not 0 <= head < model.cfg.n_heads:
        raise ValueError("Invalid patch target")
    tokens, labels = relay.cases()
    tokens = tokens.to(next(model.parameters()).device)
    predictions, _ = _readout(model(tokens))
    if not torch.equal(predictions.cpu(), labels):
        raise ValueError("Relay calibration failed")
    quiet, pulse = tokens[::8], tokens[1::8]
    marker = int(case[0])
    index = marker - 4
    if not 0 <= index < 8 or pulse[index].tolist() != list(case):
        raise ValueError("Selected event is not an isolated pulse")
    names = [f"blocks.{i}.attn.hook_z" for i in range(model.cfg.n_layers)]
    original, with_signal = model.run_with_cache(pulse, names_filter=names.__contains__)
    reference, no_signal = model.run_with_cache(quiet, names_filter=names.__contains__)
    base, margin = _readout(original)
    off, _ = _readout(reference)
    sham = _apply(model, pulse, names[layer], head, with_signal[names[layer]])
    torch.testing.assert_close(sham, original)
    rows = []
    for lnum, name in enumerate(names):
        for h in range(model.cfg.n_heads):
            patched, m = _readout(_apply(model, pulse, name, h, no_signal[name]))
            zero, mz = _readout(_apply(model, pulse, name, h, None))
            rows.append(
                dict(
                    layer=lnum,
                    head=h,
                    donor_bits=patched.tolist(),
                    donor_margins=m.tolist(),
                    zero_bits=zero.tolist(),
                    zero_margins=mz.tolist(),
                    flips=int((patched != base).sum()),
                    zero_flips=int((zero != base).sum()),
                )
            )
    selected = rows[layer * model.cfg.n_heads + head]
    return dict(
        hook=names[layer],
        head=head,
        layer=layer,
        marker=marker,
        position=-1,
        pulse_tokens=pulse[index].tolist(),
        donor_tokens=quiet[index].tolist(),
        sham_verified=True,
        original=int(base[index]),
        quiet=int(off[index]),
        patched=selected["donor_bits"][index],
        zero=selected["zero_bits"][index],
        original_margin=float(margin[index]),
        donor_margin=selected["donor_margins"][index],
        zero_margin=selected["zero_margins"][index],
        markers=list(range(4, 12)),
        margins=margin.tolist(),
        cases=rows,
        calibration_correct=int((predictions.cpu() == labels).sum()),
    )


@torch.inference_mode()
def replay_branch(model, patch, n, rounds, trigger, source, observed, batch_size):
    """Feed the actual intervened output to all subsequent agents, without editing their logits."""
    device = next(model.parameters()).device
    signal = torch.tensor([patch["pulse_tokens"]], device=device)
    quiet = torch.tensor([patch["donor_tokens"]], device=device)
    name = patch["hook"]
    _, cache = model.run_with_cache(quiet, names_filter=lambda key: key == name)
    changed = _apply(model, signal, name, patch["head"], cache[name])
    bit, margin = _readout(changed)
    if bit.item() != patch["patched"] or abs(margin.item() - patch["donor_margin"]) > 0.0001:
        raise ValueError("Single-agent replay disagrees with the head screen")
    ids = torch.arange(n, device=device)
    baseline = torch.as_tensor(observed, device=device, dtype=torch.long)
    patched = baseline[:trigger].clone()
    patched[-1, source] = bit.item()
    previous = patched[-1]
    results = [*patched.unbind()]
    for r in range(trigger + 1, rounds + 1):
        tokens, _ = relay.inputs(ids, r, previous, n, source)
        previous = torch.cat([_readout(model(chunk))[0] for chunk in tokens.split(batch_size)])
        if not torch.equal(previous, tokens[:, 1:4].amax(1)):
            raise ValueError("Counterfactual messages disagree with the relay rule")
        results.append(previous)
    result = torch.stack(results)
    if not torch.equal(result[: trigger - 1], baseline[: trigger - 1]):
        raise AssertionError("Patched trajectory changed the past")
    return result.cpu().numpy().astype("uint8")
