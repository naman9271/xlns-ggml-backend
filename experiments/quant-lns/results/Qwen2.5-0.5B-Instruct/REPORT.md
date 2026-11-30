# Weight quantization x LNS arithmetic: Qwen2.5-0.5B-Instruct

458 scored positions. Truth: F32 arithmetic with F16 weights (perplexity 5.745). For a run with weights in format q, the logit error splits exactly into

- `quant`: F32 arithmetic on q weights minus truth (what quantization alone does)
- `lns`: the run minus F32 arithmetic on q weights (what the arithmetic alone does)
- `total` = quant + lns, so total² = quant² + lns² + 2·cos·quant·lns

Relative errors are ||d|| / ||truth logits|| over every position and vocabulary entry. `cos` is the cosine between the two error vectors: 0 means independent errors that add in quadrature, > 0 means they compound (point the same way), < 0 means they partly cancel. `native` is stock llama.cpp on the CPU, which rounds activations to F16 / Q8 inside its dot products.

## 1. Error decomposition

![cosine](figures/cos.svg)

![total vs quadrature](figures/quadrature.svg)

| weights | config | quant | lns | total | sqrt(q²+l²) | q+l | cos | total / quadrature |
|---|---|---|---|---|---|---|---|---|
| F16 | native | 0.00% | 0.13% | 0.13% | 0.13% | 0.13% | +0.000 | 1.000 |
| F16 | base | 0.00% | 35.78% | 35.78% | 35.78% | 35.78% | +0.000 | 1.000 |
| F16 | monte | 0.00% | 25.89% | 25.89% | 25.89% | 25.89% | +0.000 | 1.000 |
| F16 | lpvip | 0.00% | 84.09% | 84.09% | 84.09% | 84.09% | +0.000 | 1.000 |
| F16 | sum32 | 0.00% | 18.34% | 18.34% | 18.34% | 18.34% | +0.000 | 1.000 |
| F16 | xlns32 | 0.00% | 0.06% | 0.06% | 0.06% | 0.06% | +0.000 | 1.000 |
| Q8_0 | native | 1.88% | 2.61% | 3.26% | 3.21% | 4.49% | +0.032 | 1.015 |
| Q8_0 | base | 1.88% | 34.98% | 34.97% | 35.03% | 36.86% | -0.033 | 0.998 |
| Q8_0 | monte | 1.88% | 27.10% | 26.99% | 27.17% | 28.98% | -0.093 | 0.994 |
| Q8_0 | lpvip | 1.88% | 84.23% | 83.99% | 84.25% | 86.10% | -0.139 | 0.997 |
| Q8_0 | sum32 | 1.88% | 18.48% | 18.48% | 18.57% | 20.36% | -0.049 | 0.995 |
| Q8_0 | xlns32 | 1.88% | 0.06% | 1.88% | 1.88% | 1.94% | +0.067 | 1.002 |
| Q4_K_M | native | 10.65% | 3.23% | 11.23% | 11.13% | 13.88% | +0.033 | 1.009 |
| Q4_K_M | base | 10.65% | 35.60% | 37.47% | 37.16% | 46.25% | +0.030 | 1.008 |
| Q4_K_M | monte | 10.65% | 27.70% | 29.28% | 29.68% | 38.35% | -0.040 | 0.987 |
| Q4_K_M | lpvip | 10.65% | 90.10% | 90.22% | 90.73% | 100.75% | -0.048 | 0.994 |
| Q4_K_M | sum32 | 10.65% | 18.85% | 21.29% | 21.65% | 29.50% | -0.039 | 0.983 |
| Q4_K_M | xlns32 | 10.65% | 0.06% | 10.65% | 10.65% | 10.71% | +0.014 | 1.000 |

## 2. KL divergence: are the two effects additive on the output distribution?

KL(truth || F32 on q) + KL(F32 on q || run) against KL(truth || run). Unlike the logit vectors, KL has no exact additive identity, so the ratio shows how far it is from additive.

| weights | config | KL quant | KL lns | sum | KL total | total / sum | top-1 total | perplexity |
|---|---|---|---|---|---|---|---|---|
| F16 | native | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.000 | 99.8% | 5.745 |
| F16 | base | 0.0000 | 0.4297 | 0.4297 | 0.4297 | 1.000 | 72.5% | 8.192 |
| F16 | monte | 0.0000 | 0.3242 | 0.3242 | 0.3242 | 1.000 | 77.5% | 7.246 |
| F16 | lpvip | 0.0000 | 5.3129 | 5.3129 | 5.3129 | 1.000 | 14.8% | 1170.210 |
| F16 | sum32 | 0.0000 | 0.1722 | 0.1722 | 0.1722 | 1.000 | 90.2% | 6.447 |
| F16 | xlns32 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.000 | 99.8% | 5.745 |
| Q8_0 | native | 0.0007 | 0.0015 | 0.0022 | 0.0024 | 1.088 | 96.1% | 5.777 |
| Q8_0 | base | 0.0007 | 0.4034 | 0.4041 | 0.4023 | 0.995 | 72.9% | 7.999 |
| Q8_0 | monte | 0.0007 | 0.3204 | 0.3211 | 0.3206 | 0.999 | 74.5% | 7.383 |
| Q8_0 | lpvip | 0.0007 | 5.0852 | 5.0859 | 5.0838 | 1.000 | 16.2% | 975.634 |
| Q8_0 | sum32 | 0.0007 | 0.1717 | 0.1724 | 0.1725 | 1.001 | 88.6% | 6.475 |
| Q8_0 | xlns32 | 0.0007 | 0.0000 | 0.0007 | 0.0007 | 1.004 | 98.3% | 5.759 |
| Q4_K_M | native | 0.0282 | 0.0023 | 0.0306 | 0.0320 | 1.045 | 89.7% | 6.065 |
| Q4_K_M | base | 0.0282 | 0.4199 | 0.4481 | 0.4686 | 1.046 | 69.4% | 8.461 |
| Q4_K_M | monte | 0.0282 | 0.3282 | 0.3565 | 0.3540 | 0.993 | 76.9% | 7.684 |
| Q4_K_M | lpvip | 0.0282 | 5.3501 | 5.3784 | 5.4306 | 1.010 | 13.8% | 1334.420 |
| Q4_K_M | sum32 | 0.0282 | 0.1721 | 0.2004 | 0.2034 | 1.015 | 87.3% | 6.769 |
| Q4_K_M | xlns32 | 0.0282 | 0.0000 | 0.0282 | 0.0282 | 1.000 | 91.3% | 6.005 |

## 3. Does the arithmetic error depend on the weight format?

![arithmetic error by weight format](figures/lns-by-format.svg)

`lns` relative error (and KL against F32 on the same weights) per configuration and format. Flat rows mean the arithmetic error is independent of the weight precision.

| config | F16 lns / KL | Q8_0 lns / KL | Q4_K_M lns / KL |
|---|---|---|---|
| native | 0.13% / 0.0000 | 2.61% / 0.0015 | 3.23% / 0.0023 |
| base | 35.78% / 0.4297 | 34.98% / 0.4034 | 35.60% / 0.4199 |
| monte | 25.89% / 0.3242 | 27.10% / 0.3204 | 27.70% / 0.3282 |
| lpvip | 84.09% / 5.3129 | 84.23% / 5.0852 | 90.10% / 5.3501 |
| sum32 | 18.34% / 0.1722 | 18.48% / 0.1717 | 18.85% / 0.1721 |
| xlns32 | 0.06% / 0.0000 | 0.06% / 0.0000 | 0.06% / 0.0000 |

