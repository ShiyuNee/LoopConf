<div align="center">

# Looping Can Improve LLM Self-Assessment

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

### 1. Set up the environment

Use **Linux, Python 3.12 and NVIDIA GPUs**. Start in a fresh workspace and run every command from the **parent directory** of `LoopConf/`. The runner expects `data/` and `models/` alongside the repository.

```bash
git clone https://github.com/ShiyuNee/LoopConf.git
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install vllm==0.35.0 pyarrow==27.0.0 huggingface_hub==2.8.0
```

These are suggested versions for [vLLM](https://pypi.org/project/vllm/0.35.0/) inference. Full GPU reproduction with this environment is unverified.

### 2. Download the data and checkpoints

Accept the [HLE Diamond access terms](https://huggingface.co/datasets/cais/hle-diamond) first. Sign in below with the same Hugging Face account.

<details>
<summary><b>📦 Download all six benchmarks</b> · 3,926 questions</summary>

If you use a SOCKS proxy, run `python -m pip install socksio` before signing in.

```bash
hf auth login

# HLE-K and HLE-R share one test file.
hf download cais/hle-diamond data/test-00000-of-00001.parquet \
  --repo-type dataset --local-dir .
mv data/test-00000-of-00001.parquet data/hle.parquet

# Natural Questions and HotpotQA
hf download Trustworthy-Information-Access/HonestyBench \
  QAPairs/nq/test.jsonl QAPairs/hq/dev.jsonl --repo-type dataset --local-dir data

# SimpleQA Verified and GPQA Diamond
hf download google/simpleqa-verified simpleqa_verified.csv \
  --repo-type dataset --local-dir data
curl -fL https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv \
  -o data/gpqa_diamond.csv
```

Keep the original row order. [Data preparation](data.py) uses seed 42 for sampling and option order and splits text-only HLE questions by partition.

</details>

The [VarLoop](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) and [judge](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) weights total about **530 GB on disk**. Allow extra space for caches and outputs. The models run sequentially. The judge offloads its Engram tables to host RAM.

```bash
hf download thinkingmachines/TML-d24-varloop-research --local-dir models/varloop
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir models/judge
```

### 3. Run the experiment

```bash
python LoopConf/run.py
```

VarLoop runs **12 settings** across four depths (1, 2, 3, 5) and three efforts (`low`, `high`, `xhigh`). Tensor parallelism defaults to two GPUs per model. To use two GPUs for VarLoop and eight for the judge, append `--tp 2 --judge-tp 8`.

<details>
<summary><b>Run Qwen and GPT-OSS baselines</b></summary>

Reuse the data and judge above. Run only the pair of commands for the model you want.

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

Qwen runs with thinking off and on. Each GPT-OSS model runs at low, medium and high effort.

</details>

## 🔬 Evaluation

| Protocol | Confidence estimate | Correctness target |
| --- | --- | --- |
| Query-level · `pre_` | Before answering | Fraction correct across ten independent answers |
| Response-level · `post_` | After answering, in the same generation | Correctness of that answer |

[Evaluation](evaluate.py) matches option letters directly and uses the judge for free-form answers. Each model keeps only questions with valid confidence scores under **both protocols in every setting**. Accuracy, mean confidence, ten-bin ECE and AUROC use these same questions.

The paper retained **3,727 of 3,926** questions for VarLoop. The released [prompts](prompts.py) use a uniform question prefix, and the [runner](run.py) starts with the larger generation budget used for retries. The retained set can vary.

## 📊 Outputs

| File under `outputs/` | Contents |
| --- | --- |
| `varloop/matched.csv` | Per-benchmark metrics and relative decoding cost. `*_all` and `*_valid` report full-set accuracy and coverage. |
| `varloop/means.csv` | Equal-weight means across the six benchmarks |
| `<model>/metrics.csv` | Qwen or GPT-OSS results by benchmark and effort |

Rerun the same command to resume. Move the model’s output directory aside before changing prompts, data or weights.
