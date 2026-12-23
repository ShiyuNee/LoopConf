<div align="center">

# Looping Can Improve LLM Self-Assessment

[![Paper on arXiv](https://img.shields.io/badge/Paper-arXiv-b5212f.svg?logo=arxiv)](https://arxiv.org/abs/2612.36998)
[![Hugging Face Paper 2612.36998](https://img.shields.io/badge/%F0%9F%A4%97%20Paper-2612.36998-ffc107.svg)](https://huggingface.co/papers/2612.36998)

**Shiyu Ni** · **Minghao Tang** · **Sunhao Dai** · **Jiafeng Guo** · **Keping Bi**

*Does deeper recurrence help a model recognize when it is wrong?*

[Key findings](#-key-findings) · [Quick start](#-quick-start) · [Evaluation](#-evaluation) · [Outputs](#-outputs)

<img src="assets/figure1.png" width="100%" alt="Figure 1. Confidence for correct and incorrect answers on SimpleQA and GPQA, and how ECE and AUROC vary with estimated decoding cost.">

<sub><b>Figure 1.</b> Query-level self-assessment on SimpleQA and GPQA. Changes in confidence and relative costs use one loop at low effort as the baseline.</sub>

</div>

## 💡 Key findings

**LoopConf** compares deeper recurrence with longer explicit reasoning in VarLoop. Across six benchmarks, we test how well the model estimates its chance of being correct before and after answering.

- **Deeper recurrence mainly lowered confidence in wrong answers.** At low effort, moving from one to five loops improved calibration on all six benchmarks.
- **More explicit reasoning can raise confidence even when the model is wrong.** On GPQA, raising effort from `low` to `xhigh` at one loop increased confidence in incorrect answers by **6.0 points**.
- **Most of the calibration gain came early.** At low effort, a second loop cut mean query-level expected calibration error (ECE) by **6.3 points** for **8.6%** more estimated decoding cost.

## 🚀 Quick start

### Requirements

- Linux with NVIDIA GPUs
- Python 3.12
- CUDA 13.x with a [compatible NVIDIA driver](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
- vLLM 0.35.0

The [default vLLM 0.35.0 wheel](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) uses CUDA 13.2. PyTorch is installed automatically with vLLM. If you use another vLLM version, make sure it supports VarLoop (Inkling 2) and the DeepSeek V4.1 judge.

### Installation

Run all commands from the **parent directory** of `LoopConf/`.

```bash
git clone https://github.com/ShiyuNee/LoopConf.git
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install vllm==0.35.0 pyarrow huggingface_hub
```

### Datasets

We start with **3,926 questions** across six benchmarks before filtering for valid confidence scores.

| Benchmark | Source | Selection | Questions |
| --- | --- | --- | ---: |
| SimpleQA Verified | [Google](https://huggingface.co/datasets/google/simpleqa-verified) | All questions | 1,000 |
| Natural Questions | [HonestyBench](https://huggingface.co/datasets/Trustworthy-Information-Access/HonestyBench/blob/main/QAPairs/nq/test.jsonl) | Random sample (seed 42) from the test split | 1,000 |
| HotpotQA | [HonestyBench](https://huggingface.co/datasets/Trustworthy-Information-Access/HonestyBench/blob/main/QAPairs/hq/dev.jsonl) | Random sample (seed 42) from the dev split | 1,000 |
| GPQA Diamond | [OpenAI Simple Evals](https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv) | All questions | 198 |
| HLE-K | [HLE Diamond](https://huggingface.co/datasets/cais/hle-diamond) | All text-only questions in the knowledge partition | 381 |
| HLE-R | [HLE Diamond](https://huggingface.co/datasets/cais/hle-diamond) | All text-only questions in the reasoning partition | 347 |
| **Total** | | | **3,926** |

We use seed 42 to sample questions from NQ and HotpotQA and to shuffle answer choices in GPQA.

### Models

| Model | `--model` | Recurrent depth | Reasoning settings | Configurations |
| --- | --- | :---: | --- | ---: |
| [VarLoop](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | `varloop` | 1, 2, 3, 5 | `low`, `high`, `xhigh` | 12 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | `qwen` | — | Thinking off / on | 2 |
| [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b) | `gpt20` | — | `low`, `medium`, `high` | 3 |
| [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) | `gpt120` | — | `low`, `medium`, `high` | 3 |

<details>
<summary><b>📦 Download commands</b></summary>

Accept the HLE Diamond access terms before signing in.

```bash
hf auth login

hf download cais/hle-diamond data/test-00000-of-00001.parquet \
  --repo-type dataset --local-dir .
mv data/test-00000-of-00001.parquet data/hle.parquet

hf download Trustworthy-Information-Access/HonestyBench \
  QAPairs/nq/test.jsonl QAPairs/hq/dev.jsonl --repo-type dataset --local-dir data

hf download google/simpleqa-verified simpleqa_verified.csv \
  --repo-type dataset --local-dir data
curl -fL https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv \
  -o data/gpqa_diamond.csv

hf download thinkingmachines/TML-d24-varloop-research --local-dir models/varloop
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir models/judge
```

</details>

### Run VarLoop

```bash
python LoopConf/run.py
```

The default run covers all 12 settings. Use `--tp` and `--judge-tp` to adjust GPU allocation.

<details>
<summary><b>Run Qwen and GPT-OSS baselines</b></summary>

```bash
hf download Qwen/Qwen3.6-35B-A3B --local-dir models/qwen
python LoopConf/run.py --model qwen

hf download openai/gpt-oss-20b --local-dir models/gpt20 \
  --exclude 'original/*' --exclude 'metal/*'
python LoopConf/run.py --model gpt20

hf download openai/gpt-oss-120b --local-dir models/gpt120 \
  --exclude 'original/*' --exclude 'metal/*'
python LoopConf/run.py --model gpt120
```

</details>

## 🔬 Evaluation

| Protocol | Confidence estimate | Correctness target |
| --- | --- | --- |
| Query-level · `pre_` | Before answering | Fraction correct across ten independent answers |
| Response-level · `post_` | After answering, in the same generation | Correctness of that answer |

[Evaluation](evaluate.py) matches option letters directly and uses the judge for free-form answers. Each model keeps only questions with valid confidence scores under **both protocols in every setting**. Accuracy, mean confidence, ten-bin ECE and AUROC use these same questions.

In the paper, **3,727 of 3,926 questions** met this criterion across all 12 VarLoop settings. The released [prompts](prompts.py) use a uniform question prefix, and the [runner](run.py) starts with the larger generation budget used for retries. The retained set can vary.

## 📊 Outputs

| File under `outputs/` | Contents |
| --- | --- |
| `varloop/matched.csv` | Per-benchmark metrics and relative decoding cost. `*_all` and `*_valid` report full-set accuracy and coverage. |
| `varloop/means.csv` | Equal-weight means across the six benchmarks |
| `<model>/metrics.csv` | Qwen or GPT-OSS results by benchmark and effort |

Rerun the same command to resume. Move the model’s output directory aside before changing prompts, data or weights.
