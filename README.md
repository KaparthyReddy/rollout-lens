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
