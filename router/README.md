# Routing independent entity-linking skills

Run these commands from the package root. Start with a new run directory and input JSONL containing query_id, mention, context_left and context_right.

```sh
python router/route.py init --input mentions.jsonl --run-dir runs/example
python router/route.py plan --run-dir runs/example --round 1
```

For each printed action, execute the named skill from skills/ on round-1/<action>.input.jsonl inside the run directory. Save its rows as <action>.output.jsonl alongside the input. Preserve query_id.

| Action | Skill output |
| --- | --- |
| run_sr | Repaired mention and its audit metadata |
| run_candidate, retry_candidate_original | Candidate rows from the default SC script |
| run_enhance | SE evidence rows, generated live or taken from a compatible cache |
| run_reranker | Run SA through its split step. Combine the agreed predictions and the disagreement tasks into one output JSONL. |
| run_arbitration | Run SA's Judge on the supplied disagreement tasks and return its predictions. |

```sh
python router/route.py merge --run-dir runs/example --round 1
```

Repeat plan and merge with increasing round numbers until merge reports all rows finished. Each state snapshot contains the prediction and route taken. Each round records decisions, reason codes and transition traces.

The mention-form gate selects SR. SC retrieves on the current mention and can retry on the original mention after an empty result. With two or more candidates, a top-two score gap below 0.5 or missing scores requests SE. SA runs on every nonempty shortlist. Only conflicting first choices go to the Judge. The original local context stays in the state when SE supplies auxiliary evidence.

## Policy modes

| Mode | Implementation | Paper correspondence |
| --- | --- | --- |
| `--policy rules` (default) | `policy.py` | Deterministic three-gate policy (`g_R`, `g_E`, `g_A`). Used by `examples/ace2004/run` (`"model": "jev-1.13.0"` in `policy.json` is legacy metadata; execution follows `rules`). |
| `--policy rules --router-model ... --router-base-url ...` | `llm_policy.py` | State-aware LLM router with an OpenAI-compatible backbone `M`, matching the paper's LLM-backed routing setup. |
| `--policy jev` | `jev_policy.py` | Optional external TypeSafe Choice adapter (not required by the paper's main setup). |

## Rules-guided model routing

Configure an OpenAI-compatible chat endpoint at initialization. Set ROUTER_API_KEY in the environment if the endpoint requires authentication.

```sh
python router/route.py init --policy rules --router-base-url "$ROUTER_BASE_URL" --router-model "$ROUTER_MODEL" --input mentions.jsonl --run-dir runs/model
python router/route.py plan --run-dir runs/model --round 1
```

The router computes the mention, ambiguity and conflict signals locally. At optional SR and SE transitions, the model receives the signals, linking state and legal actions and selects the next action. Mandatory transitions proceed locally. A failed call or invalid choice stops planning before the round is written.

## JEV routing

Select the routing policy when initializing a run. The default is the deterministic three-gate policy. For TypeSafe Choice routing, set TYPESAFE_API_KEY in the environment and initialize with:

```sh
python router/route.py init --policy jev --input mentions.jsonl --run-dir runs/jev-example
python router/route.py plan --run-dir runs/jev-example --round 1
```

The plan command sends the mention, local context, candidate summary, gate signals and legal choices to TypeSafe when both run and skip are available for SR or SE. Mandatory transitions, including Judge after a ranking conflict, are local. The action instructions and choice criteria are in jev_policy.py. The original experiment used the model identifier jev-1.13.0; use --jev-model at initialization to select another supported version. Decisions and cached service responses are stored in the run directory. Merge skill outputs as above.
