# Weight quantization x LNS arithmetic: SmolLM2-135M-Instruct

447 scored positions. Truth: F32 arithmetic with F16 weights (perplexity 8.210). For a run with weights in format q, the logit error splits exactly into

- `quant`: F32 arithmetic on q weights minus truth (what quantization alone does)
- `lns`: the run minus F32 arithmetic on q weights (what the arithmetic alone does)
- `total` = quant + lns, so total² = quant² + lns² + 2·cos·quant·lns

Relative errors are ||d|| / ||truth logits|| over every position and vocabulary entry. `cos` is the cosine between the two error vectors: 0 means independent errors that add in quadrature, > 0 means they compound (point the same way), < 0 means they partly cancel. `native` is stock llama.cpp on the CPU, which rounds activations to F16 / Q8 inside its dot products.

## 1. Error decomposition

![cosine](figures/cos.svg)

![total vs quadrature](figures/quadrature.svg)

| weights | config | quant | lns | total | sqrt(q²+l²) | q+l | cos | total / quadrature |
|---|---|---|---|---|---|---|---|---|
| F16 | native | 0.00% | 0.11% | 0.11% | 0.11% | 0.11% | +0.000 | 1.000 |
| F16 | base | 0.00% | 29.23% | 29.23% | 29.23% | 29.23% | +0.000 | 1.000 |
| F16 | monte | 0.00% | 21.33% | 21.33% | 21.33% | 21.33% | +0.000 | 1.000 |
| F16 | lpvip | 0.00% | 103.72% | 103.72% | 103.72% | 103.72% | +0.000 | 1.000 |
| F16 | sum32 | 0.00% | 17.52% | 17.52% | 17.52% | 17.52% | +0.000 | 1.000 |
| F16 | xlns32 | 0.00% | 0.04% | 0.04% | 0.04% | 0.04% | +0.000 | 1.000 |
| Q8_0 | native | 2.74% | 3.25% | 4.07% | 4.25% | 5.99% | -0.085 | 0.957 |
| Q8_0 | base | 2.74% | 29.46% | 29.49% | 29.58% | 32.19% | -0.032 | 0.997 |
| Q8_0 | monte | 2.74% | 21.22% | 21.63% | 21.39% | 23.95% | +0.087 | 1.011 |
| Q8_0 | lpvip | 2.74% | 103.70% | 104.85% | 103.73% | 106.43% | +0.408 | 1.011 |
| Q8_0 | sum32 | 2.74% | 17.41% | 17.10% | 17.62% | 20.15% | -0.192 | 0.970 |
| Q8_0 | xlns32 | 2.74% | 0.04% | 2.74% | 2.74% | 2.78% | +0.041 | 1.001 |
| Q4_K_M | native | 24.24% | 4.23% | 25.78% | 24.61% | 28.47% | +0.289 | 1.048 |
| Q4_K_M | base | 24.24% | 27.74% | 40.93% | 36.84% | 51.98% | +0.237 | 1.111 |
| Q4_K_M | monte | 24.24% | 20.34% | 36.62% | 31.65% | 44.58% | +0.344 | 1.157 |
| Q4_K_M | lpvip | 24.24% | 99.48% | 116.22% | 102.39% | 123.72% | +0.627 | 1.135 |
| Q4_K_M | sum32 | 24.24% | 14.15% | 28.69% | 28.07% | 38.39% | +0.052 | 1.022 |
| Q4_K_M | xlns32 | 24.24% | 0.04% | 24.25% | 24.24% | 24.29% | +0.192 | 1.000 |

## 2. KL divergence: are the two effects additive on the output distribution?

KL(truth || F32 on q) + KL(F32 on q || run) against KL(truth || run). Unlike the logit vectors, KL has no exact additive identity, so the ratio shows how far it is from additive.

| weights | config | KL quant | KL lns | sum | KL total | total / sum | top-1 total | perplexity |
|---|---|---|---|---|---|---|---|---|
| F16 | native | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.000 | 100.0% | 8.210 |
| F16 | base | 0.0000 | 0.2537 | 0.2537 | 0.2537 | 1.000 | 74.0% | 11.030 |
| F16 | monte | 0.0000 | 0.1755 | 0.1755 | 0.1755 | 1.000 | 77.4% | 9.597 |
| F16 | lpvip | 0.0000 | 1.6514 | 1.6514 | 1.6514 | 1.000 | 42.5% | 32.445 |
| F16 | sum32 | 0.0000 | 0.0544 | 0.0544 | 0.0544 | 1.000 | 88.6% | 8.626 |
| F16 | xlns32 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.000 | 100.0% | 8.210 |
| Q8_0 | native | 0.0015 | 0.0027 | 0.0042 | 0.0039 | 0.936 | 96.0% | 8.249 |
| Q8_0 | base | 0.0015 | 0.2574 | 0.2589 | 0.2590 | 1.000 | 73.2% | 11.261 |
| Q8_0 | monte | 0.0015 | 0.1820 | 0.1835 | 0.1811 | 0.987 | 77.2% | 9.519 |
| Q8_0 | lpvip | 0.0015 | 1.6494 | 1.6509 | 1.6530 | 1.001 | 42.3% | 32.525 |
| Q8_0 | sum32 | 0.0015 | 0.0521 | 0.0536 | 0.0523 | 0.975 | 88.4% | 8.613 |
| Q8_0 | xlns32 | 0.0015 | 0.0000 | 0.0015 | 0.0015 | 1.001 | 97.1% | 8.219 |
| Q4_K_M | native | 0.0554 | 0.0047 | 0.0601 | 0.0602 | 1.002 | 87.7% | 8.479 |
| Q4_K_M | base | 0.0554 | 0.2695 | 0.3249 | 0.3394 | 1.045 | 70.7% | 11.421 |
| Q4_K_M | monte | 0.0554 | 0.1954 | 0.2508 | 0.2603 | 1.038 | 74.0% | 9.843 |
| Q4_K_M | lpvip | 0.0554 | 1.6312 | 1.6866 | 1.7022 | 1.009 | 42.3% | 34.157 |
| Q4_K_M | sum32 | 0.0554 | 0.0521 | 0.1074 | 0.1164 | 1.083 | 83.9% | 8.943 |
| Q4_K_M | xlns32 | 0.0554 | 0.0000 | 0.0554 | 0.0554 | 1.000 | 86.6% | 8.527 |

## 3. Does the arithmetic error depend on the weight format?

![arithmetic error by weight format](figures/lns-by-format.svg)

`lns` relative error (and KL against F32 on the same weights) per configuration and format. Flat rows mean the arithmetic error is independent of the weight precision.

| config | F16 lns / KL | Q8_0 lns / KL | Q4_K_M lns / KL |
|---|---|---|---|
| native | 0.11% / 0.0000 | 3.25% / 0.0027 | 4.23% / 0.0047 |
| base | 29.23% / 0.2537 | 29.46% / 0.2574 | 27.74% / 0.2695 |
| monte | 21.33% / 0.1755 | 21.22% / 0.1820 | 20.34% / 0.1954 |
| lpvip | 103.72% / 1.6514 | 103.70% / 1.6494 | 99.48% / 1.6312 |
| sum32 | 17.52% / 0.0544 | 17.41% / 0.0521 | 14.15% / 0.0521 |
| xlns32 | 0.04% / 0.0000 | 0.04% / 0.0000 | 0.04% / 0.0000 |

