# Offline preference training and fixed-prefix probes

[Experiment results and definitions](../../project-delivery/offline-preference-20261203/REPORT.md) · [Matched CE/B results](../../project-delivery/offline-preference-20261203/paired-summary.json) · [Stage 1 gate](../../project-delivery/offline-preference-20261203/stage1-gate.json)

## Replay published actions on CPU

Run from the repository root with Python 3.10+ and the standard library.

```bash
python experiments/csi_po/verify_dev22.py
```

[dev22_roles.csv](dev22_roles.csv) contains 374 fixed prefixes per policy, keyed by a randomly assigned source label, decision fork and condition. The 22 sources each have five ordinary diagnostic prefixes and twelve price-boundary prefixes. The table retains the first-turn role from the rescored parent, CE, B, C and D predictions. It omits prompts, product IDs, full outputs, model weights and original source keys.

- `buy`, `rec` and `stop` identify an immediate purchase, the specified recovery action and a legal stop. The remaining labels distinguish other tools, alternative selections, malformed calls and invalid arguments.
- `C_candidate_role` compares C's saved full-action log probabilities for buy versus recovery at fork 1 and buy versus stop at fork 2. Equal scores map to `tie`. `C_tool` records the tool parsed from C's open generation, with an empty field for an unparseable call.
- [verify_dev22.py](verify_dev22.py) checks the full key set, recomputes paired action counts and compares the action gate with the published JSON. Candidate log-odds magnitudes require the original scores. The script reports C's two-candidate ranking separately from the decoded actions used by the gate.

For CPU checks of the two-pass gradient, sparse supervised logits, EOS handling and argument validation, install PyTorch, jsonschema and pytest in your environment and run

```bash
python -m pytest -q experiments/csi_po/test_csi_po.py
```

## Model runs with external inputs

Training and generation require a compatible Transformers/PEFT environment, PyTorch and the standard SFT parent checkpoint. The probe also uses jsonschema and the repository's [frozen EOS configuration](../grpo_recovery/hf_eval_service.py#L15). Supply the training bundles, replay trajectories and diagnostic contexts separately. The anonymous role table supports metric replay only.

| Entry point | Inputs and behavior |
|---|---|
| [train_csi_po.py](train_csi_po.py) | `--model`, `--bundles`, `--replays`, `--arm`, `--output`. Each bundle groups contexts, candidates, witness labels and optional continuation examples for one source. Replay JSONL rows carry messages and tools. `--dry-run` reads the files and prints the schedule and input fingerprints. |
| [csi_loss.py](csi_loss.py) | Pure CE uses `--arm indep_pref --w-pref 0`. B uses `--arm indep_pref`, C uses `--arm cross_only`, and D uses `--arm csi_po` with the default loss weights. Each run initializes independently from the same parent. |
| [run_fixed_prefix_probe.py](run_fixed_prefix_probe.py) | Provide `--model`, optional `--adapter`, `--antishortcut`, `--boundary-stress`, and a fresh `--output` directory. Each probe uses the frozen contexts, legal tools and candidate messages. |
| [rescore_turns.py](rescore_turns.py) | The archived stage 1 runs were rescored at the first chat or native EOS. This release applies the same first-turn parser and JSON Schema checks during generation and preserves the original decoded text. |
| [eval_csi_metrics.py](eval_csi_metrics.py) | For a fresh action gate, pass `--stage1-b`, `--stage1-c`, `--stage1-d`, optional `--stage1-parent` and `--data-dir` containing `diag_antishortcut_dev22.jsonl` and `diag_boundary_stress_dev22.jsonl`. The evaluator checks predictions against the diagnostic keys before pairing by source. |
