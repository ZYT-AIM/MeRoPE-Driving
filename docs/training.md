# Train the paper 20k DiT

Follow [installation](install.md) and [data preparation](data.md). Run commands from MeRoPE-Driving. Training starts from the Wan2.2 TI2V-5B Diffusers transformer. You do not need a trained MeRoPE checkpoint. The [245k recipe](five-training.md) has its own training entry point.

## Two-step check

Use at least four windows. Keep the short manifest beside the original one so relative paths still resolve.

```bash
head -n 4 "$DATA/train.jsonl" > "$DATA/short.jsonl"
python -m driving.data.cache --wan "$WAN" --manifest "$DATA/short.jsonl"
torchrun --standalone --nproc-per-node 2 -m driving.train --wan "$WAN" \
  --manifest "$DATA/short.jsonl" --steps 2 --output output/short.safetensors
python -m driving.data.prepare --video clip.mp4 --output output/reload-input
python -m driving.data.cache --wan "$WAN" --manifest output/reload-input/test.jsonl --prefix
python -m driving.generate --wan "$WAN" --manifest output/reload-input/test.jsonl --mode 20k \
  --weights output/short.safetensors --output output/reload
```

Supply a [demo video](../README.md#run-the-demo). Look for two finite losses and a playable 49-frame `output/reload/demo.mp4`. The tiny run tests weight loading.

## Full training

Cache 49 frames per window. Run this once on a single node with eight GPUs, or use the multi-node launcher below with `-m driving.data.cache` in place of `-m driving.train` and omit `--output`. Wait for all workers to exit. The cache stores unnormalized FP32 VAE means under `$DATA/cache/train/`. Existing files are skipped.

```bash
torchrun --standalone --nproc-per-node 8 -m driving.data.cache --wan "$WAN" --manifest "$DATA/train.jsonl"
```

Use eight nodes with eight GPUs each. On every node activate the same environment, export `WAN`, `DATA` and `PYTHONPATH`, and use the same shared inputs and output directory. Set `MASTER_ADDR` to the reachable hostname of node zero, `MASTER_PORT` to a shared free port and `NODE_RANK` to a different integer from 0 through 7. Run once per node.

```bash
torchrun --nnodes 8 --nproc-per-node 8 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" -m driving.train \
  --wan "$WAN" --manifest "$DATA/train.jsonl" --steps 20000 --output output/model.safetensors
```

FSDP2 shards across groups of four GPUs. Each GPU processes one clip per update with no accumulation. We train all DiT parameters on future-only flow matching with a clean nine-frame prefix, BF16 compute, FP32 master weights and AdamW at 1e-5. The compact loader shuffles 1,280,000 draws with seed 20260913. The batch order can differ from the original FastVideo run.

Rank zero exports the final BF16 DiT as `output/model.safetensors`. Set `export DIT="$PWD/output/model.safetensors"` for [inference](inference.md) or [evaluation](evaluation.md). This file contains model parameters only. The script does not save optimizer state or resume interrupted training.
