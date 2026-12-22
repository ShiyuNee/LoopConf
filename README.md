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

Use Linux, Python 3.10+ and GPUs that can serve the target model and judge sequentially. Choose a vLLM build with the required reasoning parsers, including Inkling and DeepSeek V4.1 for the main experiment.

```bash
git clone https://github.com/ShiyuNee/LoopConf.git
python -m pip install vllm pyarrow
```

Run commands from the **parent directory** of `LoopConf/`. Place the checkpoints in `models/` and the benchmarks in `data/` alongside the repository.

<details>
<summary><b>📦 Model and dataset downloads</b> · Sources and exact paths</summary>

| Resource | Local path |
| --- | --- |
| [VarLoop](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | `models/varloop/` |
| [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · Judge | `models/judge/` |
| [Natural Questions and HotpotQA](https://huggingface.co/datasets/Trustworthy-Information-Access/HonestyBench/tree/main/QAPairs) | `data/QAPairs/nq/test.jsonl`<br>`data/QAPairs/hq/dev.jsonl` |
| [SimpleQA Verified](https://huggingface.co/datasets/google/simpleqa-verified) | `data/simpleqa_verified.csv` |
| [GPQA Diamond](https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv) | `data/gpqa_diamond.csv` |
| [HLE Diamond](https://huggingface.co/datasets/cais/hle-diamond/tree/main/data) · Test split, access required | `data/hle.parquet` |

Preserve the source row order. [Data preparation](data.py) uses seed 42 for sampling and option order, and splits text-only HLE questions into knowledge and reasoning groups.

</details>

### Run VarLoop

```bash
python LoopConf/run.py
```

This runs **12 settings** across four depths (1, 2, 3, 5) and three efforts (`low`, `high`, `xhigh`). Tensor parallelism defaults to two GPUs. Set `--tp 2 --judge-tp 8` to use eight GPUs for the judge.

<details>
<summary><b>Run Qwen and GPT-OSS baselines</b></summary>

Place the selected checkpoint in the indicated directory. The judge and data are shared.

```bash
python LoopConf/run.py --model qwen     # models/qwen/    Qwen3.6-35B-A3B
python LoopConf/run.py --model gpt20    # models/gpt20/   GPT-OSS-20B
python LoopConf/run.py --model gpt120   # models/gpt120/  GPT-OSS-120B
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
