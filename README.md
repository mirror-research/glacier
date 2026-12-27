<p align="center"><img src="assets/banner.png" alt="Glacier 4B by Mirror" width="100%"></p>

<p align="center">
  <a href="https://huggingface.co/mirror-research/Glacier-4B"><b>Model</b></a> ·
  <a href="https://huggingface.co/datasets/mirror-research/MDI-150"><b>MDI-150</b></a> ·
  <a href="https://github.com/mirror-research/glacier/releases"><b>Release</b></a> ·
  <a href="docs/Glacier-Technical-Report-Part-I.pdf"><b>Technical report (Part I)</b></a>
</p>

# Glacier 4B

Glacier 4B is Mirror's Android action model. Given a goal and a screenshot, it predicts the next action: the operation (`CLICK`, `TYPE`, `OPEN_APP`), where on screen, and the exact arguments.

It keeps the open OS-Atlas-Pro-4B foundation frozen and adds 3,145,728 parameters trained by Mirror, plus Mirror's own preference tuning, data and benchmark.

This repository has the code to **run** Glacier 4B and to **score** predictions on **MDI-150**, Mirror's own benchmark.

## Highlights

- **+10.7 points operation, +12.9 click grounding, +12.0 exact action** over the same frozen foundation on MDI-150.
- **Top of MDI-150** for operation (91.33%) and exact action (71.33%) among five tested models; tied for best click grounding (68.57%).
- **52 documented experiments** on what raises and lowers accuracy on Android.

![With and without Mirror's layers](assets/ablation.png)

## What Mirror built

![What Mirror built](assets/stack.png)

## Results

![MDI-150](assets/mdi150.png)

| Model | Operation | Click grounding | Exact action |
|---|---|---|---|
| **Glacier 4B** | **91.33%** (137/150) | **68.57%** (48/70) | **71.33%** (107/150) |
| GUI-Owl 1.5 2B | 87.33% | 68.57% | 66.67% |
| OS-Atlas-Pro-4B | 80.67% (121/150) | 55.71% (39/70) | 59.33% (89/150) |
| Laya Android | 61.33% | 37.14% | not supported |
| Qwen3-VL 4B (Q4_K_M) | 5.33% | 0.00% | 4.67% |

MDI-150 is 150 recorded Android states (70 `CLICK`, 40 `TYPE`, 40 `OPEN_APP`). Each model ran unchanged in its native action format.

**Reported vs. reproduced.** OS-Atlas reports 84.69% operation accuracy on AndroidControl. On 160 held-out steps, Mirror measured OS-Atlas-Pro-4B at 52.5%, and an earlier Mirror adapter (a separate checkpoint, not the released Glacier 4B) at 70.0%. The protocols differ (model variant, split, goal level, scorer), so this is not a like-for-like re-run.

![Reported vs reproduced](assets/reported.png)

## What moves accuracy

![What moves accuracy](assets/effects.png)

## Technical report

[Glacier: From Action Prediction to Reliable Mobile Agents — Part I](docs/Glacier-Technical-Report-Part-I.pdf) ([Markdown](docs/Glacier-Technical-Report-Part-I.md)) covers Mirror's earlier compact and accessibility-based models, from the 5.13M-parameter pilot through V24, and why higher step accuracy did not always mean more completed tasks. Part II, covering Glacier 4B, is in preparation.

## Install

```bash
git clone https://github.com/mirror-research/glacier.git
cd glacier
pip install -e .
```

Anyone can download and run Glacier 4B. The measured configuration uses an NVIDIA CUDA GPU with NF4 quantization. Without CUDA, the same code loads the model unquantized in BF16 on an Apple Silicon GPU (macOS 14+) or on the CPU: this needs about 9 GB of free memory, is slower, and is not the configuration behind the reported scores. The pinned dependencies are listed in `pyproject.toml` and install from PyPI. To use a specific CUDA build of PyTorch instead, install it first, for example CUDA 13.2:

```bash
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
pip install -e .
```

The parser, scorer and tests run on any machine with Python 3.10 or newer, without a GPU.

## Quick start

Download the frozen foundation and the Glacier 4B adapter, then predict one action:

```bash
hf download OS-Copilot/OS-Atlas-Pro-4B --revision 06b790b907d82f29bb317ba889e6888805953036 --local-dir foundation
hf download mirror-research/Glacier-4B --local-dir glacier-4b

python examples/predict.py \
  --snapshot foundation \
  --adapter glacier-4b \
  --image examples/screen.png \
  --goal "Open settings and turn on Wi-Fi"
```

## Score predictions on MDI-150

1. Rebuild the 150-case manifest from your own copy of AndroidControl with `reconstruct_local.py` from the [MDI-150 dataset](https://huggingface.co/datasets/mirror-research/MDI-150):

```bash
python reconstruct_local.py --ids MDI-150-IDs.csv --episodes <episodes-folder> --screens <screens-folder> --output manifest.json
```

2. Run Glacier 4B on every case (CUDA GPU recommended; Apple GPU or CPU also work, more slowly):

```bash
python -m glacier.eval.predict_mdi150 --manifest manifest.json --snapshot foundation --adapter glacier-4b --output predictions
```

3. Score the predictions (CPU):

```bash
python -m glacier.eval mdi150 --manifest manifest.json --predictions predictions
python -m unittest discover -s tests
```

The [MDI-150 dataset](https://huggingface.co/datasets/mirror-research/MDI-150) lists episode and step IDs only, with code to rebuild the 150 cases from the original AndroidControl release. No screenshots are redistributed. A GPU check re-ran 10 predetermined MDI-150 cases and matched the saved outputs, parsed actions and scores exactly.

## Repository layout

```
glacier/            inference and action parsing
glacier/eval/       MDI-150 prediction runner and scorers (operation, grounding, exact action)
examples/           runnable example
configs/            adapter and preference-tuning configurations
tests/              CPU tests for parsing and scoring
assets/             figures
docs/               technical report
```

## Scope

Results measure single-step action prediction on recorded states. They are not autonomous multi-step task completion, on-phone performance, or an official full AndroidControl or AndroidWorld score. Do not use Glacier 4B to control a real device without a human or a safety layer confirming each action.

## Citation

```bibtex
@misc{mirror2026glacier,
  title  = {Glacier 4B: An Android Action Model},
  author = {{Mirror}},
  year   = {2026},
  url    = {https://github.com/mirror-research/glacier}
}
```

## Licence

Mirror's code is released under Apache-2.0. Glacier 4B builds on OS-Atlas-Pro-4B and on InternVL preprocessing conventions (MIT), and references AndroidControl; their terms apply. See [NOTICE](NOTICE) and [LICENSES/InternVL-MIT.txt](LICENSES/InternVL-MIT.txt). The model and dataset cards describe the source terms in full.
