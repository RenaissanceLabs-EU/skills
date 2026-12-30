---
name: training-strategy
description: Choose a baseline and post-training algorithm from a user task, demonstrations, preference pairs, verifier quality, privacy, GPU memory, measured throughput and compute budget. Compare retrieval, classifiers, LoRA SFT, DPO and verifiable RL.
---

# Training strategy

Translate a task into the smallest experiment that can change a decision. Ask about missing constraints only when they affect the next step. Use measured hardware performance for budget estimates.

```bash
python3 scripts/training_strategy.py "Extract order fields" --rows 500 --gpu-hours 2 --gpus 1 --tokens 400000 --tps 120
```

- Count reviewed training rows and preference pairs separately. Reserve validation and final test groups before augmentation. Establish a prompt or rules baseline.
- Pass --verifier for a tested deterministic grader. Only pass --reward-variation after observing different rewards for completions of the same prompt. Use grader-audit where supported. Sparse or constant rewards need investigation.
- Use --private to flag local handling. Pass --vram in GiB per device and --params in billions for a single-device weight floor. Include activations, optimizer state and workspace in a measured peak before launch.
- Use --budget and --price in the same currency per GPU-hour. Throughput is aggregate tokens per second across --gpus. Include all passes in --tokens. Sampling, evaluation, idle and provider fees may add cost. This is not a Tinker quote.
- Review heuristic routing with the user’s actual goal. Recommendations are independent of executor availability. DPO needs compatible training software. Never launch a paid job from this recommendation alone.
