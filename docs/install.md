# Installation

Use Linux, Python 3.12 and an NVIDIA GPU with BF16 support. Clone [MeRoPE](https://github.com/ZYT-AIM/MeRoPE) alongside this checkout and use the core API with `grid_channels` and `camera_blocks`. Run all `python -m` and `torchrun` commands from the MeRoPE-Driving root. The following commands use PyTorch 2.8 with CUDA 12.8 and the [Diffusers version of Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers).

```bash
git clone https://github.com/ZYT-AIM/MeRoPE.git
git clone https://github.com/ZYT-AIM/MeRoPE-Driving.git
cd MeRoPE-Driving
python3.12 -m venv ../driving-env
source ../driving-env/bin/activate
python -m pip install -r requirements.txt
export MEROPE_ROOT="$(cd ../MeRoPE && pwd)"
export PYTHONPATH="$MEROPE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WAN="$PWD/../Wan2.2-TI2V-5B-Diffusers"
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir "$WAN"
```

Place the desired MeRoPE DiT file in this directory. The files are distributed separately from the source. Check each file against [weights.sha256](../weights.sha256) with `sha256sum --check --ignore-missing weights.sha256`. Inference uses Wan's tokenizer, text encoder and VAE. Training also needs its transformer.

Use Bash and run the remaining commands in the same environment. Training from Wan does not require MeRoPE weights. See [paper data](data.md) or [five-source data](five-data.md) for the Waymo reader. Only the [WorldEngine renderer](worldengine.md) needs the extra SimEngine and gsplat dependencies.

```bash
python -c 'from driving import evaluate, generate, train; import driving.five.train; print(evaluate.SPLITS)'
```
