# Weight quantization × LNS arithmetic

Real deployments quantize the weights (Q4_K_M, Q8_0) and an LNS accelerator
would also round the arithmetic. Do the two errors simply add in quadrature
(independent), compound (point the same way), or cancel, and does the LNS
error itself depend on how precise the weights are?

## Method

- **One source.** For each model the F16 GGUF is downloaded once, and Q8_0
  and Q4_K_M are made from it with `llama-quantize`. The formats differ only
  in quantization. Experiments 1 and 2 use the existing Q4_K_M files; this one
  uses its own.
- **Pure F32 references.** The stock CPU backend rounds activations to F16 or
  Q8 inside its dot products. So each reference runs on a temporary
  dequantized F32 GGUF (`llama-quantize --allow-requantize … F32`), which is
  deleted once its logits are saved. *truth* is F32 arithmetic on F16
  weights.
- **Exact split.** For a run on weights q, `quant-probe` splits the logit
  error against truth over every position and vocabulary entry:
  - `quant` = F32(q) − truth
  - `lns` = run − F32(q)
  - `total` = quant + lns

  Since ‖total‖² = ‖quant‖² + ‖lns‖² + 2⟨quant, lns⟩, the cosine of the two
  vectors decides quadrature (≈ 0), compounding (> 0) or cancelling (< 0).
  The KL counterparts (KL(truth‖F32(q)) + KL(F32(q)‖run) against KL(truth‖run))
  and top-1 agreement are reported too.
- **Configurations,** on each of F16, Q8_0 and Q4_K_M:
  - LNSCUDA16 with base, monte, lpvip and sum32
  - LNSCUDA32
  - `native`: stock llama.cpp on the CPU

  These are bit-identical to the CPU LNS backends, except that xlns32 can
  differ in the last ulp of libm.
- **Prompts:** the same 7 prompts (447 positions) as op-sensitivity.

## Files

| File | Role |
|---|---|
| `run.sh` | Everything: builds the trees (`setup.sh --cuda`, which also runs its short inference checks), downloads, runs, writes the reports, removes the temporary files. |
| `download.sh` | Downloads the two F16 GGUFs into `build/models/` (bartowski's SmolLM2 f16, Qwen's official fp16). |
| `quant-probe.cpp` | Runs the prompts; saves logits (`--save`) or decomposes against `--ref` (truth) and `--ref2` (F32 on the same weights). |
| `run.py` | Quantize, references, then the 18 configurations per model, one process at a time; `results/<model>/runs.jsonl`, resumable. |
| `report.py` | `results/<model>/runs.jsonl` → `results/<model>/REPORT.md`. |

## How to run

```bash
experiments/quant-lns/run.sh                         # build, download, run, report
SKIP_SETUP=1 experiments/quant-lns/run.sh            # trees already built
experiments/quant-lns/run.sh --models smollm2 --quants F16,Q4_K_M
```

**Stopping and resuming.** Ctrl-C or `kill` is safe at any point:
- the configuration in progress is discarded, while every finished one stays
  in `results/`;
- temporary files are removed: the dequantized F32 GGUF, partial downloads,
  partial quantizations and reference logits;
- the next `run.sh` resumes where it stopped;
- a second `run.sh` started while one is running is refused.

**Where the files go.**
- After a complete run `build/exp-quant` is removed (set `KEEP_WORK=1` to
  keep it).
- The models in `build/models` (F16, Q8_0, Q4_K_M) are kept for reruns.
  `CLEAN_MODELS=1` removes them. They take about 0.5 GB for SmolLM2 and
  2.2 GB for Qwen2.5-0.5B, plus one temporary F32 GGUF at a time of up to
  2 GB.
