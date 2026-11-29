# rollout-lens

Step-level **trajectory evaluation** and head-to-head **agent evaluation** for LLM agents acting in RL environments. Reads JSONL rollouts (currently the `pygym.trajectory.v1` format from [pygym-bench](https://github.com/KaparthyReddy/pygym-bench)) and answers two questions:

1. **How did the agent behave?** Per-step diagnostics (invalid actions, redundant test runs, unverified submits, visible-vs-hidden test gaps), per-rollout metrics and a failure-mode taxonomy.
2. **Which agent is better, and is the difference real?** Per-agent scores with confidence intervals and paired head-to-head comparisons.

Pure Python standard library, with no paid services and no network calls.

## Commands

```bash
rollout-lens summary   examples/data/                 # per-agent scores and failure modes
rollout-lens timeline  examples/data/ --task lru_sim  # step-by-step view with flags
rollout-lens compare   examples/data/                 # leaderboard + paired comparisons
rollout-lens report    examples/data/ -o report.md    # full markdown report
```

## Failure-mode taxonomy

| Mode | Meaning |
|------|---------|
| `success_first_try` | Solved with no repair after feedback |
| `success_after_repair` | Solved after editing following test feedback |
| `overfit_to_visible` | Passed every visible test, failed hidden tests |
| `wrong_solution` | Submitted code that failed visible and hidden tests |
| `code_error` | Submission crashed, timed out or failed to load |
| `no_attempt` | Never wrote any code |
| `out_of_steps` | Ran out of steps without submitting |

## Adding another environment

Write an adapter `dict -> Rollout` and register it with `rollout_lens.loaders.register_adapter("your.schema.v1", fn)`.

## Example

Run on the bundled `examples/data`: 60 rollouts of 5 agents (two baselines and three local Ollama models) on the 12-task pygym-bench suite.

| Agent | Solved | Success (95% CI) | Mean reward |
|---|---|---|---|
| ollama:qwen2.5:7b-instruct | 12/12 | 100% (76%-100%) | +0.970 |
| ollama:llama3.1:8b | 12/12 | 100% (76%-100%) | +0.968 |
| ollama:llama3.2:3b | 10/12 | 83% (55%-95%) | +0.881 |

What the trajectory analysis adds beyond the scores:

- Both failures of llama3.2:3b (`lru_sim`, `eval_rpn`) are `overfit_to_visible`: the code passed every visible test and then failed hidden tests (4/6 and 3/6).
- llama3.1:8b solved all 12 but needed a repair loop on `lru_sim`; its first attempt failed the visible tests.
- Head-to-head, llama3.2:3b vs qwen2.5:7b is **not** a clear difference (reward difference -0.089, 95% CI [-0.217, +0.000]). 10/12 against 12/12 looks decisive, but 12 tasks are too few to separate them, which is why the tool reports intervals and only declares a winner when the interval excludes zero.

![CI](https://github.com/KaparthyReddy/rollout-lens/actions/workflows/ci.yml/badge.svg)
