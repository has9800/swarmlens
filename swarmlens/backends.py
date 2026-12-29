"""TransformerLens adapter. The orchestration layer supplies identities and edges."""

import torch


def _names(layer):
    return (f"blocks.{layer}.hook_resid_post", f"blocks.{layer}.attn.hook_z")


class TransformerLensBackend:
    """Use an existing HookedTransformer. No tokenizer or model download is required."""

    def __init__(self, model, layers=None):
        self.model = model
        if model.training:
            raise ValueError("Call model.eval() before tracing")
        self.layers = tuple(range(model.cfg.n_layers) if layers is None else layers)
        if (
            not self.layers
            or len(set(self.layers)) != len(self.layers)
            or any(not 0 <= i < model.cfg.n_layers for i in self.layers)
        ):
            raise ValueError("Invalid or duplicate layer")
        self.names = {name for layer in self.layers for name in _names(layer)}
        missing = self.names.difference(model.hook_dict)
        if missing:
            raise ValueError(f"Missing TransformerLens hooks: {missing}")
        self.heads = model.cfg.n_heads
        self.width = model.cfg.d_model

    @torch.inference_mode()
    def capture(self, tokens, probe_heads=False, raw_limit=0):
        """Observe one equal-length unpadded batch. Read out at the last position.

        Raw rows are bounded, prioritizing unusual vectors within the microbatch.
        Only the selected rows and final-position summaries survive the call.
        """
        if tokens.ndim != 2 or not tokens.numel() or tokens.shape[1] > self.model.cfg.n_ctx:
            raise ValueError("Pass a nonempty [batch,position] within the context window")
        logits, cache = self.model.run_with_cache(
            tokens, names_filter=self.names.__contains__, return_cache_object=False
        )
        final = logits[:, -1].float()
        confidence, output = final.max(dim=-1)
        rs = [cache[_names(layer)[0]] for layer in self.layers]
        zs = [cache[_names(layer)[1]] for layer in self.layers]
        residual = torch.stack([x[:, -1].float() for x in rs], dim=1)
        strength = torch.stack([x[:, -1].float().norm(dim=-1) for x in zs], dim=1)
        summary = dict(residual=residual, heads=strength, output=output, score=confidence)
        raw = {}
        if raw_limit > 0:
            distance = (residual - residual.mean(0)).square().sum(dim=(1, 2))
            sel = torch.argsort(distance, descending=True, stable=True)[:raw_limit]
            raw = {
                "index": sel,
                "residual": torch.stack([r[sel].float() for r in rs], dim=1),
                "z": torch.stack([z[sel].float() for z in zs], dim=1),
            }
        del logits, cache, rs, zs, final
        if probe_heads:
            deltas = []
            alternatives = []
            for layer in self.layers:
                changes = []
                guesses = []
                for head in range(self.heads):
                    altered = self.intervene(tokens, layer, head=head)
                    changes.append(altered.gather(1, output[:, None]).squeeze(1) - confidence)
                    guesses.append(altered.argmax(-1))
                deltas.append(torch.stack(changes, dim=1))
                alternatives.append(torch.stack(guesses, dim=1))
            summary["delta"] = torch.stack(deltas, dim=1)
            summary["alternative"] = torch.stack(alternatives, dim=1)
        return summary, raw

    @torch.inference_mode()
    def intervene(self, tokens, layer, *, head=None, feature=None, value=0.0):
        """Ablate one attention head at all positions, or set one final residual coordinate."""
        if layer not in self.layers or (head is None) == (feature is None):
            raise ValueError("Select a recorded layer and exactly one head or feature")
        if head is not None:
            if not 0 <= head < self.heads:
                raise ValueError("Head index out of bounds")
            name = _names(layer)[1]

            def change(x, hook):
                y = x.clone()
                y[:, :, head, :] = 0
                return y
        else:
            if not 0 <= feature < self.width or not torch.isfinite(torch.tensor(value)):
                raise ValueError("Invalid feature or patch value")
            name = _names(layer)[0]

            def change(x, hook):
                y = x.clone()
                y[:, -1, feature] = value
                return y

        return self.model.run_with_hooks(tokens, fwd_hooks=[(name, change)])[:, -1].float()


def observe_batches(adapter, tokens, batch_size=256, raw_rows=0, probe_heads=False):
    """Collect bounded microbatches. All returned tensors stay on their originating device."""
    if batch_size < 1 or len(tokens) < 1 or raw_rows < 0:
        raise ValueError("Check batch size, tokens and retention")
    summaries = []
    raws = []
    for start in range(0, len(tokens), batch_size):
        end = min(start + batch_size, len(tokens))
        limit = (end * raw_rows) // len(tokens) - (start * raw_rows) // len(tokens)
        values, raw = adapter.capture(tokens[start:end], probe_heads, limit)
        summaries.append(values)
        if raw:
            raw["index"] = raw["index"] + start
            raws.append(raw)

    def concat(batches):
        return (
            {key: torch.cat([b[key] for b in batches], dim=0) for key in batches[0]} if batches else {}
        )

    return concat(summaries), concat(raws)
