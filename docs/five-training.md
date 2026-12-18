# Train the five-source 245k DiT

Complete [installation](install.md), [data conversion, reference indexing and VAE caching](five-data.md). Start from Wan2.2 TI2V-5B. The 20k checkpoint and WorldEngine assets are unnecessary here.

## Training stages

| `--stage` | Global updates | Global batch | Original GPU count | Inputs |
| --- | ---: | ---: | ---: | --- |
| `base` | 1–100,000 | 128 | 16 × 8 | Nine observed frames |
| `continue` | 100,001–200,000 | 288 | 36 × 8 | Nine observed frames |
| `reference` | 200,001–245,000 | 288 | 36 × 8 | Prefix, reference images or both |

Each update uses 49 or 81 frames from one source. The front view is the only prediction target. In the last stage, sample up to four distinct images from one available reference pool, choosing uniformly between same-log and revisit when both exist. Given available references, 40% of draws keep only the prefix, 30% keep only the images and 30% keep both. Without a reference, keep the prefix. Side and rear views use their [own resolutions](five-data.md#get-the-data).

The DiT trains with logit-normal flow matching, text dropout of 0.1, AdamW at 1e-5, weight decay 0.01 and gradient clipping at 1. The loss excludes all clean inputs. FSDP2 shards over four GPUs with FP32 parameters and reductions and BF16 computation. The shared Wan implementation uses PyTorch SDPA throughout. The original training used FlexAttention for the first two stages. Attention kernels, initialization and locally selected windows can affect the final weights.

## Multi-node launch

Use shared `WAN`, `DATA` and `RUN` directories and the same checkout and `PYTHONPATH` on all nodes. Set `MASTER_ADDR` to the reachable hostname of node zero and `MASTER_PORT` to a shared free port. Assign `NODE_RANK` from zero to `NODES - 1`. Start the command on every node once per stage. Wait for each stage to finish before launching the next one.

```bash
export RUN="$PWD/output/five"
export STAGE=base NODES=16
torchrun --nnodes "$NODES" --nproc-per-node 8 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" -m driving.five.train \
  --stage "$STAGE" --wan "$WAN" --data "$DATA" --output "$RUN"
```

Run the same command with `STAGE=continue NODES=36`, then `STAGE=reference NODES=36`. Keep `RUN` unchanged. Each stage restores the previous model and AdamW moments and starts its own schedule at row zero.

For a smaller run, use a multiple of four GPUs that divides the global batch. Each GPU takes one clip per microbatch. The script accumulates gradients to keep the global batch fixed. Add `--checkpoint-blocks` to trade compute for activation memory. For example, these two commands save and resume the first stage on eight GPUs. Use a separate output directory for this check.

```bash
torchrun --standalone --nproc-per-node 8 -m driving.five.train --stage base \
  --wan "$WAN" --data "$DATA" --output output/check-five --until 1 --checkpoint-blocks
torchrun --standalone --nproc-per-node 8 -m driving.five.train --stage base \
  --wan "$WAN" --data "$DATA" --output output/check-five --resume 1 --until 2 --checkpoint-blocks
```

## Resume and export

Use the last completed `step-<number>` directory with `step.json`. Pass its global update as `--resume` in the matching stage, for example `--stage reference --resume 220000`. Checkpoints use [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/2.8/distributed.checkpoint.html) and contain the model and optimizer. Keep the data and schedules fixed. The first two stages save every 20,000 updates, the last every 5,000. Each checkpoint is about 58 GiB. The script keeps all checkpoints. The reference stage stops if the median gradient norm over 100 updates exceeds 1.

At 245,000 updates, rank zero also writes a BF16 DiT without the optimizer. To repeat that export from a completed checkpoint, use `--stage reference --resume 245000` with the original run directory.

```bash
export DIT245="$RUN/MeRoPE-Driving-245k.safetensors"
```

Use that file for [both inference modes](inference.md) and the [paired benchmark](evaluation.md#paired-245k-benchmark). Evaluation uses the same three held-out datasets as 20k.
