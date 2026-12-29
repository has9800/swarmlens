# Can two GPUs find the same source together?

SwarmLens gives each GPU 5,000 of the 10,000 agents. The GPUs use NVIDIA's NCCL library to combine measurements and exchange the agents' decisions. Can they use the combined results to find which agent received a signal in round 2? The recorded experiment gives us a known answer to check against.

## Run it on one machine

Use one Linux machine with two visible NVIDIA GPUs, Python 3.10–3.12, CUDA-enabled PyTorch with NCCL, and NumPy. The project targets PyTorch 2.8.0 and NumPy 1.26.4. A machine image with these installed saves setup time. The default run reads the included measurements offline. There is no model download or API key.

Upload the ZIP as supplied. In the folder containing it, run this command.

```bash
python SwarmLens-GitHub.zip
```

For an extracted copy, run `python gpu_test.py` instead. The launcher starts one process per GPU. No separate launcher command is needed.

**Watch the rental clock.** Check the combined rate for both cards and the provider's minimum charges before starting. Set a provider spending limit or shutdown timer if available. The launcher limits the worker job to 300 seconds by default. That timer only stops the processes it started. Save the report and stop the rental as soon as you finish, even on a failure.

## Watch the test

Run `python gpu_test.py --viewer` to open one local tab for all workers. Choose a round to inspect message counts, the highest-ranked group and agent, and the difference from the reference statistics. Updates come from worker 0 after each timed calculation. Only the launcher can mark the test as passed after checking every worker. The viewer adds a little work outside the measured interval.

Add `--live` to run the model again as a second phase. The phase menu separates recorded measurements from fresh model outputs. To try both phases on a CPU with MPI and the project dependencies installed, run `python gpu_test.py --cpu-rehearsal --live --viewer`.

On a rented machine with SSH access, forward a local port before starting the test. Replace `user@host` with your SSH destination.

```bash
ssh -L 8765:127.0.0.1:8765 user@host
```

In that remote shell, run `python gpu_test.py --viewer --no-browser --viewer-port 8765`. Open the printed link in your own browser while the job runs. Keep the URL private. The server listens only on the remote machine's loopback address and stops when the run ends. A successful run saves `viewer.html` beside `result.json` for offline use.

## Read the result

The command prints the location of `runs/nccl-<time>/result.json`. Save it with `workers.log` and the two `worker-*.json` files. Use a new output directory for every run.

| Result | Meaning |
| --- | --- |
| `NCCL_PASS` | The workers used NCCL on separate GPUs and all checks passed. Look for `nccl_verified: true`. |
| `BLOCKED` | The hardware or software check failed. Confirm that PyTorch sees both GPUs and supports NCCL. |
| `FAILED` | A worker, a comparison or the time limit failed. Read the error in the report and the last lines of the log. |
| `READY` | The optional `--check` only inspected the setup. It starts no workers and writes no report. |
| `CPU_REHEARSAL_PASS` | An explicitly requested rehearsal used MPI on CPUs. NCCL remains unverified. |

A missing or incomplete report gives no evidence of a pass. The default command stops if fewer than two GPUs are visible.

## How the test uses the statistics

1. **Check the math when the split is uneven.** One GPU gets 52 agents and the other gets 51. One measurement differs sharply between the two groups. Giving both groups equal weight would produce a wrong average. The test also covers a constant measurement and seven measurement columns split between two cards.
2. **Combine the measurements.** Each round, each agent has 72 numbers from inside the model. The GPUs add counts and sums together, split the work of calculating spread, then share those results. Each worker checks every mean and population standard deviation against an independent NumPy calculation on all rows. The allowed absolute error is one billionth.
3. **Use the results.** Each GPU scores its agents by how far their measurements lie from the shared average, accounting for the spread of each measurement. Constant columns contribute zero. The score is the root mean square of these standardized differences. Workers combine scores and counts for groups of 100 consecutive IDs, then each proposes one agent from the highest-scoring group. The ranking code gets no messages or signal location. The test checks the scores in all 16 rounds and requires **group 17, agent 1701** to win in round 2.
4. **Check every delivery.** The test checks 160,000 decisions and 300,000 message deliveries. In the two-GPU split, 150,000 deliveries cross between workers. Separate numbered tags catch a mix-up even if two agents sent the same value. Each worker reconstructs the whole output list in agent order.

The test knows which round to check. It measures how well the combined statistics locate a known signal in a controlled task. Finding an unusual agent alone cannot prove it caused a later event. The [paired replay](README.md#what-the-demo-measures) tests the effect of intervening.

## How much data goes into the calculations?

These are the [two-worker CPU rehearsal](validation/recorded-2cpu.json) sizes for one worker in one round. The GPU test checks those same buffer sizes when two GPUs are used.

| Data | Bytes |
| --- | ---: |
| 5,000 agents × 72 local measurements × 4 bytes | 1,440,000 |
| Inputs for combined means and spread | 1,448 |
| Inputs for group ranking and one candidate | 1,616 |
| **Total for statistics and ranking** | **3,064** |
| Agent outputs, counted separately | 40,000 |

The 3,064 bytes count the input arrays supplied to the communication calls. Actual network traffic depends on how the library implements those calls. The separate test tags and setup checks are excluded. Each CPU process also reads the full recorded round to check the answers independently. The GPUs receive only their assigned measurements. The test uses one shared small model across many logical agents.

The report includes the slowest worker's time each round in `max_worker_ms_by_round`. This covers statistics, ranking and output exchange. Loading data, tags, the independent checks and model inference are timed separately or excluded. This is a correctness test. It cannot establish a speedup or predict performance across multiple machines.

## Optional runs

- Add `--check` to inspect the machine before launching. Add `--timeout 120` to limit the worker job to two minutes. Use `--out runs/first-test` to choose a new folder.
- Add `--live` to also run the bundled transformer from scratch, combine its fresh measurements, rank the agents again and verify each output. This requires the full project dependencies. From an extracted copy with CUDA-enabled PyTorch 2.8.0 installed, run `python -m pip install -e .` followed by `python gpu_test.py --live`. The report separates any rounding differences in model outputs from the accuracy of the combined statistics.
- With a local MPI installation and mpi4py, use `python gpu_test.py --cpu-rehearsal` to test the same logic on CPUs. The [three-worker live rehearsal](validation/live-3cpu.json) used `--cpu-rehearsal --workers 3 --live` to split the agents 3,334 / 3,333 / 3,333. With the project test dependencies installed, `SWARMLENS_TEST_MPI=1 python -m pytest -q -rs` runs both rehearsals and the hardware test if two GPUs with NCCL are available.

The communication calls are [AllReduce, ReduceScatter and AllGather](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html). [PyTorch's distributed launcher](https://docs.pytorch.org/docs/2.8/elastic/run.html) starts the workers. See [the measurement checks](swarmlens/gpu_check.py), [the shared aggregation code](swarmlens/distributed.py) and [the ranking code](swarmlens/triage.py).
