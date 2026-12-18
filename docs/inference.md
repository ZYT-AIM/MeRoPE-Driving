# Inference

Create the input with the [demo](../README.md#run-the-demo) or supply your own [manifest](inputs.md). Set `DIT` to your [20k export](training.md) or `DIT245` to your [245k export](five-training.md), or use the default filenames below. Run only the modes for which you have weights.

The 20k model uses 50 FlowUniPC steps and text guidance of 3. The 245k model uses 50 Euler steps with the driving prompt and always encodes the first nine observed RGB frames. It does not need a latent cache.

```bash
export DEMO=output/input/test.jsonl
python -m driving.data.cache --wan "$WAN" --manifest "$DEMO" --prefix
python -m driving.generate --wan "$WAN" --manifest "$DEMO" --mode 20k \
  --weights "${DIT:-MeRoPE-Driving-20k.safetensors}" --output output/paper
python -m driving.generate --wan "$WAN" --manifest "$DEMO" --mode 245k \
  --weights "${DIT245:-MeRoPE-Driving-245k.safetensors}" --output output/no-ref
python -m driving.generate --wan "$WAN" --manifest "$DEMO" --mode 245k-ref \
  --weights "${DIT245:-MeRoPE-Driving-245k.safetensors}" --output output/with-ref
```

For `245k-ref` on a standalone clip, add `"references":"refs/clip01.npy"` to the row. Supply four uint8 RGB images [4,H,W,3] at frame positions 0, 16, 32 and 48. Include `reference_c2w`, `reference_K` and `reference_distortion` in the camera NPZ with four rows each in the same world coordinates. Each image is encoded separately. The [paired benchmark](evaluation.md#paired-245k-benchmark) extracts these frames directly from held-out scenes. Using future observations is an offline, reference-conditioned task. The no-reference mode only reads the observed prefix and target cameras.

To load a trained DiT in Python, import `network` from [`driving.weights`](../driving/weights.py) and call `network(path)` with a local safetensors path. It creates the Wan2.2 model with MeRoPE and loads all tensors strictly. The [generation script](../driving/generate.py) pairs it with the Wan tokenizer, text encoder and VAE. To generate many independent clips in parallel, replace `python -m driving.generate` with `torchrun --standalone --nproc-per-node 8 -m driving.generate`.
