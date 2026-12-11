# Policy zoo

Trained policies, ready to play in the site or to fine-tune with `mjpipe train ... --finetune-from <folder>/model.zip`.

| Folder | Robot | Task | Files |
|---|---|---|---|
| `arm6_reach` | [`examples/arm6.urdf`](../examples/arm6.urdf) | reach a target point | `policy.onnx`, `policy.json`, `model.zip` (SB3, for fine-tuning), `eval.json`, `eval_randomized.json`, `train_log.json` |
| `semi_humanoid_reach` | [`examples/semi_humanoid.urdf`](../examples/semi_humanoid.urdf) | each hand reaches its own target | the same |

`mjpipe eval zoo/arm6_reach` evaluates a zoo policy again.
