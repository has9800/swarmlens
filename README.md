# SwarmLens

SwarmLens helps you find where a change started in a group of AI agents. Follow their messages, look inside the first agent that changed, and replay the experiment to see whether that change mattered.

## Mission

When a group of AI agents does something unexpected or harmful, SwarmLens should help researchers answer four questions.

1. Which agent started it?
2. How did it spread?
3. What happened inside the responsible agents?
4. Can we intervene to prevent it?

The evidence may point to several agents, a shared input, or no clear source. SwarmLens should report that uncertainty. A message arriving before an error is a clue. Replaying the same situation with one change helps us test whether the message mattered.

**[Try the interactive demo](https://has9800.github.io/swarmlens/)** · [Download the offline version](https://raw.githubusercontent.com/has9800/swarmlens/main/examples/relay10k/trial.html)

Explore the recorded 10,000-agent experiment in your browser. Select **Locate source** to find the first agent that changed. Follow its messages to the next two agents, then select **Compare patch** to see what happened when we changed the sender’s calculation.

[Two-GPU NCCL test](GPU_TEST.md) · [Proposed language experiment on one GPU](NEXT_EXPERIMENT.md) · [CPU check with 32 agents at a time](validation/batch-size.json)

## What we learned

In a simple message-passing game, one agent received a signal. By round 16 all 10,000 agents were passing it on. SwarmLens found the original sender by comparing what changed inside each agent, without using the signal’s starting location. We then changed one small part of that sender’s calculation and replayed what followed. In this example the signal went no further.

**Why the signal doubles.** We gave each sender two recipients to make the spread easy to trace. The number of agents sending a 1 grew from 1 to 2, 4, 8 and so on. This early growth is exponential. Once recipients overlapped, the count went from 8,192 to the full 10,000. Real swarms may pass messages unevenly, change them or ignore them altogether.

The result depended on the sender’s input. The same change stopped the sender in six of eight variations. All agents used the same small model trained to pass signals along. Whether the tool can find the cause of a mistake in a group exchanging sentences is still an open question.

## What the demo measures

The included two-layer, four-head transformer was trained on the entire truth table for a one-bit relay. Each logical agent shares its weights. In a round, each agent reads five tokens representing its fixed marker, two inbound bits, one external pulse bit and a readout position. It emits a greedy token. The next round consumes the actual output tokens. Agent i sends to 2i and 2i + 1 modulo N. Each round is synchronous. The real network runs in microbatches.

| Recorded run | Result |
| --- | ---: |
| Logical agents | 10,000 |
| Rounds | 16 |
| Observed agent decisions | 160,000 |
| Validated message deliveries | 300,000 |
| Raw activation rows retained under a 1 MiB cap | 1,243 |
| First shift, found from residuals alone | Round 2, group 17, agent 1701 |
| First recipients | 3402 and 3403 |
| Agents sending 1 in the last observed round | 10,000 |
| Agents sending 1 in the last patched round | 0 |

For every agent the experiment concatenates the two final-position post-block residuals and measures their Euclidean distance from that agent’s round 1 reference. It scans for the first shift above 0.00003, a numerical tolerance for this experiment. It ranks groups of 100 consecutive IDs by mean distance and selects the largest change within the top group. The detector takes no output labels or pulse IDs as scoring inputs. The verifier separately checks the wiring, injected pulse, and truth table. Groups here are ID ranges, not learned communities.

The chosen sender had marker 6. At the final token we replaced layer 1, head 1 of `blocks.1.attn.hook_z` with that head's activation from the same input with the pulse switched off. Layer and head indices start at zero. The sender's logit for 1 minus its logit for 0 moved from +7.864 to −0.551. Reinserting the original activation left its logits unchanged. Zeroing that same head at the final token left the output at 1.

The new bit went to the sender's two recipients. The model then recomputed all 140,000 downstream decisions in rounds 3–16. Of those, 26,382 outputs changed. The head and example were selected after screening. The same donor patch flipped six of eight marker cases. Markers 4 and 11 retained the original output. The tests also exercise all eight cases end to end in small swarms.

**Limits.** This demonstrates observability and message-mediated effects on a constructed task. It uses one shared small model and a known spreading rule. The model saw all 64 cases during training. The results cannot establish generalization to independent language agents, a general safety detector, or 10,000 simultaneous model deployments. A residual coordinate is not automatically an interpretable feature. Attention and activation shifts alone do not establish causation.

## Reproduce on CPU

Use Python 3.12 on Linux to match the tested setup. From the project root, run these commands in a fresh shell. The first install uses the CPU PyTorch index. The wheel, checkpoint, and explorer need no API keys or remote model downloads.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
python -m pytest -q
swarmlens doctor
swarmlens-trial --out runs/relay10k
```

Open `runs/relay10k/trial.html`. Choose a fresh output directory for each new recording. To analyze a recorded trace again, use `swarmlens-trial --trace runs/relay10k`. That command refreshes derived files in the run directory. To try a different intervention, specify `--layer 0 --head 2`. The browser head sweep shows measured local effects. Changing the downstream intervention requires running the command again.

The bundled example omits the large, derived JSONL file. Recreate it and inspect the sender with these commands.

```bash
swarmlens verify examples/relay10k
swarmlens inspect examples/relay10k --round 2 --agent 1701 --save-raw sender.npz
swarmlens replay examples/relay10k --round 2 --agent 1701 --layer 1 --head 1
swarmlens replay examples/relay10k --round 2 --agent 1701 --layer 0 --feature 3 --value 25
```

The generic `replay --head` command ablates a head at all positions in one forward pass. The paired trial uses a matched donor at the last position and propagates the result. These are different interventions.

## Watch a run live

After installation, add `--viewer` to open a browser tab as the experiment starts.

```bash
swarmlens-trial --out runs/watch-01 --viewer
```

Watch the message map fill in as each round finishes. Select an earlier round, search for an agent ID, or follow a message to its recipient. **Follow latest** catches up without stopping the experiment. The live groups show how many agents are sending a signal. Once the checks and replay finish, the full report opens in the same tab with the measured activation changes and intervention comparison. If you paused on a round, choose **Open full report** when you're ready.

| Command | Saved interactive report |
| --- | --- |
| `swarmlens-trial --out runs/trial-01 --viewer` | `runs/trial-01/trial.html` |
| `swarmlens run --out runs/small-01 --viewer` | `runs/small-01/explorer.html` |
| `python gpu_test.py --out runs/gpu-01 --viewer` | `runs/gpu-01/viewer.html` |

The viewer uses a temporary address on your machine. It prints the link in the terminal and closes the server when the run ends. Reopen the saved HTML file anytime. No sign-in or upload is needed. The [Source Sans 3](https://fonts.google.com/specimen/Source+Sans+3) font is included in each report under the [SIL Open Font License](swarmlens/assets/OFL.txt). Skip `--viewer` to keep the usual terminal workflow. With `swarmlens run --no-html --viewer`, you can watch the run without saving an HTML report.

### From a Python test

Each row holds one round of choices in agent order. Track how many agents choose 7.

```python
from swarmlens import LiveViewer

outputs_by_round = [[4, 4, 7], [7, 4, 7], [7, 7, 7]]
viewer = LiveViewer(rounds=3, track_output=7)
viewer.watch(outputs_by_round)
```

The viewer counts 1, 2, then 3 agents. You can also pass a generator that yields each round as it finishes. Add `save="runs/my-test-01.html"` to `LiveViewer` to keep a copy at a fresh path. Without `track_output`, custom runs show the number of distinct choices.

If you already use `TraceSession`, pass `viewer=view` inside a `with LiveViewer() as view:` block. Each `session.step(...)` sends the outputs automatically. For distributed Python code, create the viewer only on worker 0.

## Trace another model

[The adapter example](examples/custom.py) records an existing TransformerLens model, uses the first round's outputs in the next round, and verifies a custom replay. Run it with `python examples/custom.py`. Supply a stable model revision ID and keep its exact weights for replay. Your orchestration code owns the conversation, routing, tokenization, and sampling settings. The recorder keeps the exact token IDs presented to the model, model ID, layer selection, rank, parent IDs and outputs. Preserve external tool state and any omitted history separately.

- `TraceSession.step` takes equal-length, unpadded input rows and previous-round sender IDs. Use −1 for an empty slot. Every worker handles a strided set of dense agent IDs.
- Pass `rank_group_size=100` to `TraceSession` on every worker to rank groups and agents from the combined measurements each round. Each worker saves the result in its round statistics. See the [scoring method](GPU_TEST.md#how-the-test-uses-the-statistics).
- The adapter records the final residual vector and per-head output norm at each selected layer. Optional raw files hold position-wise residual and head vectors, with priority given to large deviations within each microbatch. The raw cap is per worker. Summary files and report size are separate.
- `swarmlens run --out runs/small --agents 32 --rounds 7 --probe-heads` builds the generic inspector with single-head ablations. Its score measures distance from the current population median at one layer. The paired experiment instead uses each agent's own initial state.
- `swarmlens report runs/small` rebuilds the generic explorer. For large custom populations, use `--no-html` while recording. Full HTML export can grow with the number of distinct rows. The compact paired report only supports the bundled relay with both layers. It checks every summary against the 64 replayed input profiles before encoding.

Each recording contains a manifest, a completion marker, worker statistics and per-round NPZ shards. The exporter writes summary JSON, a JSONL trace and optionally a portable HTML view. The trial also writes `trial.json` and `trial.html`. Treat exports from private models as sensitive since inputs and activations may be present.

## Reproduce the parallel check

The two-worker CPU test used Open MPI 5 and mpi4py. Install a local MPI runtime first. The two invocations below use the same batch size and a total raw budget of 1 MiB. Both workers must see the same output directory.

```bash
python -m pip install -e ".[mpi]"
mpiexec --bind-to none --mca btl self,sm -n 2 python -m swarmlens run --backend mpi --agents 10000 --rounds 16 --pulse 1701 --raw-mb 0.5 --batch-size 512 --no-html --out runs/two-workers
python tools/compare_workers.py runs/relay10k runs/two-workers --out runs/comparison.json
```

The workers all-reduce sums and counts, reduce-scatter squared deviations, and all-gather the standard deviations and output tokens. Only summary statistics and one output token per agent cross the worker boundary during collection. Rank 0 verifies disk shards afterward. This synchronous design replicates the output vector on every worker.

[The recorded comparison](validation/parallel.json) shows identical routing, tokens, outputs, residuals, head norms and top logits for the one- and two-worker CPU runs. Raw retention can differ because selection is local to each microbatch. Recording times are machine-specific and exclude analysis, checkpoint loading, and startup.

## Test GPU communication and statistics

Can SwarmLens combine each GPU's measurements and use the result to find the agent that started the signal? The [NCCL test](GPU_TEST.md) splits the 10,000 agents between two NVIDIA GPUs on one Linux machine. It checks the calculations, group rankings and message deliveries independently. Run the downloaded archive directly with `python SwarmLens-GitHub.zip`. From an extracted copy with CUDA-enabled PyTorch and NumPy, run the following command.

```bash
python gpu_test.py
```

Add `--viewer` for a live view of the communication test. For a rented machine, see [how to watch over SSH](GPU_TEST.md#watch-the-test).

A successful hardware run prints `NCCL_PASS`. The included [two-worker rehearsal](validation/recorded-2cpu.json) and [three-worker live rehearsal](validation/live-3cpu.json) used CPUs and MPI. Hardware verification is still pending. Gloo also remains unverified in this environment.

## Optional browser check

With Playwright for Python and its Chromium browser installed, run `python tools/browser_check.py` from the project root. Set `CHROMIUM` to an existing Chromium executable if needed. This checks the supplied trial offline at widths of 320, 390, 820 and 1,380 pixels, including source selection, recipient navigation, layer and head controls, marker comparisons, and JSON export. Screenshots are written under `runs/browser-check`. Run `python tools/live_browser_check.py` to check live updates, past-round selection, following the latest round and opening the finished report.
