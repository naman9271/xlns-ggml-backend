#!/usr/bin/env python3

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import runlib  # noqa: E402
import plot  # noqa: E402

QUANTS = ["F16", "Q8_0", "Q4_K_M"]
CONFIGS = ["native", "base", "monte", "lpvip", "sum32", "xlns32"]
QUANT_SLOT = {"F16": 5, "Q8_0": 6, "Q4_K_M": 7}


def figure(w, made, name, alt):
    if made:
        w(f"![{alt}](figures/{name}.svg)\n")


def quant_series(runs, quants, key):
    return [(q, QUANT_SLOT[q], [key(runs[f"{q}/{c}"]) if f"{q}/{c}" in runs else None for c in CONFIGS]) for q in quants]


def main():
    d = sys.argv[1]
    runs = {r["id"]: r for r in runlib.load_jsonl(os.path.join(d, "runs.jsonl"))}
    any_run = next(iter(runs.values()))
    out = []
    w = out.append
    w(f"# Weight quantization x LNS arithmetic: {os.path.basename(os.path.normpath(d))}\n")
    w(f"{any_run['positions']} scored positions. Truth: F32 arithmetic with F16 weights (perplexity "
      f"{any_run['ppl_truth']:.3f}). For a run with weights in format q, the logit error splits exactly into\n")
    w("- `quant`: F32 arithmetic on q weights minus truth (what quantization alone does)")
    w("- `lns`: the run minus F32 arithmetic on q weights (what the arithmetic alone does)")
    w("- `total` = quant + lns, so total² = quant² + lns² + 2·cos·quant·lns\n")
    w("Relative errors are ||d|| / ||truth logits|| over every position and vocabulary entry. `cos` is the "
      "cosine between the two error vectors: 0 means independent errors that add in quadrature, > 0 means "
      "they compound (point the same way), < 0 means they partly cancel. `native` is stock llama.cpp on the "
      "CPU, which rounds activations to F16 / Q8 inside its dot products.\n")

    figs = os.path.join(d, "figures")
    short = os.path.basename(os.path.normpath(d)).split("-Instruct")[0]
    quants = [q for q in QUANTS if any(f"{q}/{c}" in runs for c in CONFIGS)]
    lossy = [q for q in quants if q != "F16"]

    w("## 1. Error decomposition\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "cos.svg"), f"{short}: do quantization and LNS errors add up independently?",
        "cosine between the two logit error vectors: 0 = independent (quadrature), > 0 = compounding, < 0 = cancelling",
        CONFIGS, quant_series(runs, lossy, lambda r: r["cos_quant_lns"]), "cosine", ref=[("0", 0.0)]), "cos", "cosine")
    figure(w, plot.bar_chart(
        os.path.join(figs, "quadrature.svg"), f"{short}: total error against the quadrature prediction",
        "||total|| / sqrt(||quant||^2 + ||lns||^2) - 1, in %: 0 = independent, > 0 = compounding, < 0 = cancelling",
        CONFIGS,
        quant_series(runs, lossy,
                     lambda r: (r["rel_total"] / r["rel_quadrature"] - 1) * 100 if r["rel_quadrature"] > 0 else None),
        "total error above the quadrature prediction (%)", ref=[("0", 0.0)]), "quadrature", "total vs quadrature")
    w("| weights | config | quant | lns | total | sqrt(q²+l²) | q+l | cos | total / quadrature |")
    w("|---|---|---|---|---|---|---|---|---|")
    for q in QUANTS:
        for c in CONFIGS:
            r = runs.get(f"{q}/{c}")
            if not r:
                continue
            ratio = r["rel_total"] / r["rel_quadrature"] if r["rel_quadrature"] > 0 else float("nan")
            w(f"| {q} | {c} | {r['rel_quant']*100:.2f}% | {r['rel_lns']*100:.2f}% | {r['rel_total']*100:.2f}% | "
              f"{r['rel_quadrature']*100:.2f}% | {r['rel_linear']*100:.2f}% | {r['cos_quant_lns']:+.3f} | {ratio:.3f} |")
    w("")

    w("## 2. KL divergence: are the two effects additive on the output distribution?\n")
    w("KL(truth || F32 on q) + KL(F32 on q || run) against KL(truth || run). Unlike the logit vectors, KL has no "
      "exact additive identity, so the ratio shows how far it is from additive.\n")
    w("| weights | config | KL quant | KL lns | sum | KL total | total / sum | top-1 total | perplexity |")
    w("|---|---|---|---|---|---|---|---|---|")
    for q in QUANTS:
        for c in CONFIGS:
            r = runs.get(f"{q}/{c}")
            if not r:
                continue
            s = r["kl_quant"] + r["kl_lns"]
            w(f"| {q} | {c} | {r['kl_quant']:.4f} | {r['kl_lns']:.4f} | {s:.4f} | {r['kl_total']:.4f} | "
              f"{r['kl_total']/s if s > 0 else float('nan'):.3f} | {r['top1_total']*100:.1f}% | {r['ppl']:.3f} |")
    w("")

    w("## 3. Does the arithmetic error depend on the weight format?\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "lns-by-format.svg"), f"{short}: arithmetic error on each weight format",
        "relative logit error of the run against F32 arithmetic on the same weights (%, log scale)", CONFIGS,
        quant_series(runs, quants, lambda r: r["rel_lns"] * 100), "arithmetic error (%)", xlog=True),
        "lns-by-format", "arithmetic error by weight format")
    w("`lns` relative error (and KL against F32 on the same weights) per configuration and format. Flat rows "
      "mean the arithmetic error is independent of the weight precision.\n")
    w("| config | " + " | ".join(f"{q} lns / KL" for q in QUANTS) + " |")
    w("|---|" + "---|" * len(QUANTS))
    for c in CONFIGS:
        cells = []
        for q in QUANTS:
            r = runs.get(f"{q}/{c}")
            cells.append(f"{r['rel_lns']*100:.2f}% / {r['kl_lns']:.4f}" if r else "-")
        w(f"| {c} | " + " | ".join(cells) + " |")
    w("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
