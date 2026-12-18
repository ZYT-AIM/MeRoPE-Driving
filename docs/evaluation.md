# Evaluation

Request access to [VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega) and authenticate with `hf auth login`. The paper used the original 1B-512 model. The [upstream guidance](https://github.com/facebookresearch/vggt-omega#pretrained-models) recommends a separate 416 model for new benchmarks. Changing the checkpoint changes the metric protocol. Follow the [VGGT-Ω license](https://github.com/facebookresearch/vggt-omega/blob/main/LICENSE).

```bash
export OMEGA_ROOT="$PWD/../vggt-omega"
export UNIFUTURE_ROOT="$PWD/../UniFuture"
git clone https://github.com/facebookresearch/vggt-omega.git "$OMEGA_ROOT"
git -C "$OMEGA_ROOT" checkout 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
git clone https://github.com/dk-liang/UniFuture.git "$UNIFUTURE_ROOT"
git -C "$UNIFUTURE_ROOT" checkout 6756cb291d9628ef33fed2f659c6627887786588
export I3D="$UNIFUTURE_ROOT/unifuture/fvd_utils/i3d_pretrained_400.pt"
export OMEGA="$PWD/output/vggt_omega_1b_512.pt"
export INCEPTION="$PWD/output/weights-inception-2015-12-05-6726825d.pth"
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir output
curl -fL "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/${INCEPTION##*/}" -o "$INCEPTION"
```

## Paper checkpoint

Build the [held-out manifests](data.md#held-out-windows) and set `DATA` to their directory. Choose the paper 20k checkpoint or set `DIT` to [your own trained model](training.md). Use a fresh directory for every run.

```bash
export DIT="${DIT:-MeRoPE-Driving-20k.safetensors}"
export PYTHONPATH="$OMEGA_ROOT:$UNIFUTURE_ROOT/unifuture/fvd_utils:$PYTHONPATH"
for split in pose49 pose81 pose121 quality49; do
  python -m driving.data.cache --wan "$WAN" --manifest "$DATA/$split.jsonl" --prefix
done
python -m driving.evaluate --data "$DATA" --wan "$WAN" --weights "$DIT" \
  --omega "$OMEGA" --inception "$INCEPTION" --i3d "$I3D" --output output/eval
python -m driving.evaluate --data "$DATA" --output output/eval --aggregate
```

For multiple nodes, replace the scoring command with the following launch on each node after caching. Set the three launcher variables as in [training](training.md#full-training), with node ranks 0 and 1 here. Run the aggregate command once after all workers finish.

```bash
torchrun --nnodes 2 --nproc-per-node 8 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" -m driving.evaluate \
  --data "$DATA" --wan "$WAN" --weights "$DIT" --omega "$OMEGA" \
  --inception "$INCEPTION" --i3d "$I3D" --output output/eval
```

Each worker handles disjoint cases for all three seed offsets. To schedule the offsets separately, run with `--offset` set to 0, 100000 and 200000 in turn. The aggregator checks all case IDs before writing `output/eval/metrics.json`.

## Reading the scores

| Paper 20k | rot (°) | tr (%) | AUC@10 | CamMC 49 / 81 / 121 | Avg | FID | FVD |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Three-seed mean | 0.898 | 1.662 | 87.884 | 1.415 / 3.02 / 6.18 | 3.54 | 7.948 | 82.979 |

The evaluator scores decoded frames in memory. FID uses antialiased bilinear resizing in TorchMetrics. Fréchet distances use double precision for the covariance calculation. Rotation, scale-aligned translation and joint AUC@10 use 49 frames. CamMC sums per-frame errors after fitting one nonnegative translation scale and normalizing both paths by the largest ground-truth displacement. The mean weights 49, 81 and 121 frames equally. The 20k model trained on 49 frames. FID uses 17,280 predicted frames per seed and FVD uses 432 predicted 40-frame sequences. The evaluator averages per-seed metrics.

## Paired 245k benchmark

Use the same four manifests and saved selection as 20k. Generate the manifests with the current [manifest builder](../driving/data/manifests.py) so they include reference camera poses. To update older controls, run `python -m driving.data.manifests test --data "$DATA" --selection "$DATA/windows.json"`. The 245k evaluator encodes the observed images directly. Skip the prefix cache. Set the three metric weights and `PYTHONPATH` as above.

```bash
export DIT245="${DIT245:-MeRoPE-Driving-245k.safetensors}"
python -m driving.evaluate --checkpoint 245k --data "$DATA" --wan "$WAN" --weights "$DIT245" \
  --omega "$OMEGA" --inception "$INCEPTION" --i3d "$I3D" --output output/paired
python -m driving.evaluate --checkpoint 245k --data "$DATA" --output output/paired --aggregate
```

For multiple nodes use the same `torchrun` prefix as for 20k on each node. Aggregate once. Each mode has 384 camera tests at each of 49, 81 and 121 frames, plus 432 quality tests at 49 frames. Both use one seed per base (offset 0), the same noise, a nine-frame prefix and 50 Euler steps. Read `no-ref` and `with-ref` separately in `output/paired/metrics.json`. Both report the full set of metrics above.

The offline reference run adds four original images at indices 0, 16, 32 and 48, even for a steered trajectory or a longer clip. Reference poses stay on the original path. Their time coordinates use a 10 Hz grid at 49 frames and recorded exposure times at 81 and 121 frames. Three images show future content. Use `no-ref` to measure prediction from the prefix alone. Neither run needs nuPlan, PhysicalAI, World Engine, maps or boxes.
