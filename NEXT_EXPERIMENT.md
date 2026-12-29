# Can one bad message change a group's answer?

A proposed first language experiment for SwarmLens. The recorded demo uses a model trained to pass along a zero or a one. This plan tests what happens when an agent can question a message instead.

## A small experiment first

Give 32 agents a fictional question such as “Which room is today's workshop in?” The organizer's current notice says Room B. In one version, one randomly chosen agent also receives a believable but outdated notice saying Room A. Hide its identity from the person or program looking for the source. Keep a separate answer key for scoring.

Give each agent a short evidence card. Some have the current notice and others have incomplete information. Ask them for one short sentence, including their best answer or “unsure.” Let each agent send its response to two other agents for four rounds. Never instruct the agents to repeat the outdated notice.

Run the same group three times, keeping the model, roles, routing, and choice of words as consistent as possible.

| Run | Change | What it tests |
| --- | --- | --- |
| Baseline | No outdated notice | How often agents make a mistake on their own |
| Exposure | One agent sees the outdated notice | Whether anyone believes or passes on the mistake |
| Intervention | Keep the outdated notice but replace the first incorrect outgoing claim with a request to check the organizer's notice | Whether changing that one message prevents later mistakes |

Repeat with different senders, room names, and wording. Include cases with no planted error. Some runs may have no wrong outgoing message. Count those as cases where the group resisted the false information. Keep them in the results. If several agents make the same mistake independently, record that too.

## Use the four mission questions

1. **Which agent started it?** Identify the first agent to assert the wrong room. Distinguish receiving a bad note from being the first to believe it. Compare the predicted source with the hidden records after the test.
2. **How did it spread?** Save the exact messages, senders, recipients, and rounds. Count how many recipients switch to the wrong answer after seeing it. A quote that rejects Room A is different from endorsing it.
3. **What happened inside the responsible agents?** Replay a few decisions with and without the outdated notice. Use TransformerLens to inspect differences. Test a candidate change inside the model and compare against a replay that restores the original value. Report when no explanation holds up.
4. **Can we intervene to prevent it?** Count wrong, correct, and unsure answers in the last round across all three runs. Fewer wrong answers are less useful if the agents simply stop answering. Distinguish a change to a message from a change inside the model.

## Fit the experiment on one GPU

Load one small language model. Give each agent its own evidence, inbox, and short history in ordinary computer memory. Process a few agents at a time. Hold all new replies until everyone finishes the round so agents processed later get no extra information. Keep the text and short measurements for everyone. Save detailed internal activity only for selected replays.

| Agents | Four rounds | Three runs of four rounds |
| ---: | ---: | ---: |
| 32 | 128 replies | 384 replies |
| 256 | 1,024 replies | 3,072 replies |
| 1,000 | 4,000 replies | 12,000 replies |
| 10,000 | 40,000 replies | 120,000 replies |

With two recipients per sender and a first wrong message in round 1, that message can reach at most 14 other agents by the end of round 4. Use the small groups to study how agents respond to evidence. Use 10,000 agents to measure whether the recorder still works at scale. To test spread across the whole population, allow more rounds or deliberately change how messages are routed and measure the cost again.

Start with a small spending limit. Measure the cost per 1,000 replies, including the same short histories, output limits, and recording settings as the larger run. Budget separately for startup, storage, idle time, and close-up replays. At a hypothetical 5 cents per 1,000 replies, 120,000 replies cost 6 dollars before those extras. If the measured price is higher, repeat smaller groups and save the large test for later. Stop the rented machine when finished.

## What has been verified

The [CPU check](validation/batch-size.json) compared the existing one-bit experiment with 32 agents processed at once against the original batch of 512. It used the same 10,000 agents and 16 rounds. All 160,000 outputs, inputs, and 300,000 message routes matched. The recorded internal summaries also agreed. This checks the scheduling method. It gives no estimate of the time needed for English conversations.

The present recorder handles a single output token per decision. The language pilot needs a short text generation loop and a record of each agent's context. GPU spending and the English trial have not started.
