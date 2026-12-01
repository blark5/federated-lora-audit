# Do Differentially Private Federated LoRA Benchmarks Measure Private Adaptation?

Sviatoslav Dekhtiar, Giang Nguyen (FIIT STU, Bratislava). Short paper (2 pages, ACM format): [Dekhtiar_Vybsem.pdf](Dekhtiar_Vybsem.pdf)

Federated LoRA fine-tuning under differential privacy is evaluated mainly on one vision benchmark: an ImageNet-22K
Swin-B fine-tuned on Tiny-ImageNet and CIFAR-100. This project audits the public code behind the numbers reported on
that benchmark (LA-LoRA, ICLR 2026) and shows that a **one-round private classifier on frozen features**, with a
valid privacy guarantee, beats the reported fine-tuning results at every privacy budget.

![Accuracy vs privacy budget](docs/accuracy_vs_epsilon.png)

## Findings

**1. The privacy mechanism in the audited code does not give the stated guarantee.**
DP-SGD clips each example's gradient before averaging. The code averages first and clips the batch mean, so one
example can move the result by up to 2C while the noise is sized for C/|B|: **32× too little noise per tensor** at
batch size 16. The clipping bound is also reset every step from the current batch's gradient norms (private data,
no privacy cost), and no privacy accountant is ever called. The same routine serves every baseline in the vision
tables. Evidence with commit-pinned line links: [audit/la_lora_audit.md](audit/la_lora_audit.md).

**2. A one-round private head beats it.** 8 clients, each noising its own sums once (local DP, LA-LoRA's setting,
same Dirichlet label split); mean ± std over 10 noise draws:

| ε (δ = 1e-5) | Method | Tiny-ImageNet | CIFAR-100 |
|---|---|---|---|
| 1 | LA-LoRA, 100 rounds (reported) | 60.68 ± 0.55 | 74.56 ± 0.52 |
| 1 | **Private NCM, 1 round** | **80.21 ± 0.18** | **77.42 ± 0.51** |
| 1 | Private ridge, 1 round | 77.35 ± 0.33 | 73.97 ± 0.19 |
| 2 | LA-LoRA (reported) | 61.03 ± 0.67 | 74.93 ± 0.32 |
| 2 | **Private NCM** | **83.18 ± 0.14** | **81.34 ± 0.21** |
| 3 | LA-LoRA (reported) | 61.97 ± 0.56 | 75.29 ± 0.35 |
| 3 | **Private NCM** | **83.85 ± 0.15** | **82.16 ± 0.15** |
| no noise | LA-LoRA fine-tuning (reported) | 82.58 | 84.21 |
| no noise | Ridge on frozen features | 86.38 | 86.06 |

Central-DP results (one trusted party) and ε = 0.5 and 8 are in the paper and `results/`.

**3. The benchmark overlaps with pretraining.** The backbone's *own* ImageNet-22K classifier head, restricted to the
Tiny-ImageNet classes with no training at all, scores **85.7%**, above LA-LoRA's *non-private* fine-tuning (82.6%).
Results on this benchmark therefore measure the pretrained backbone more than private adaptation.

**Recommendation:** benchmarks for private federated fine-tuning should use data disjoint from pretraining, report a
frozen-head baseline, and clip per example with a stated privacy accountant.

## Method

Each image passes once through the frozen Swin-B; features are scaled to unit length, which bounds every example's
contribution (like clipping at C = 1). Each method releases sums **once**, so there is no accounting over steps.

- **Private nearest class mean (NCM):** per-class feature sums (sensitivity 1) with Gaussian noise; a test image
  takes the class whose noisy sum points closest in cosine. Sums need no class counts.
- **Private ridge regression:** releases `Σ x xᵀ` (1024 × 1024) and `Σ x yᵀ` jointly (sensitivity √2). The server
  solves ridge with **spectral flooring**: every eigenvalue of the noisy matrix below λ is raised to λ before
  inverting. λ = s·√(2d) depends only on the noise, not the data: it is about the largest eigenvalue of the
  symmetrised Gaussian noise matrix (edge of the semicircle law), so the inverse always exists and no noise
  direction gets amplified.
- **Calibration:** noise multipliers from the analytic Gaussian mechanism (Balle & Wang, 2018), checked against
  `dp_accounting`'s PLD accountant in the tests.
- **Federated:** each client noises its own sums and sends them once; the server adds them. Only totals are used,
  so the result does not depend on how the data is split across clients.

## Repository

```
our_src/extract_features.py   download Tiny-ImageNet / CIFAR-100, extract frozen Swin-B (22K) features
our_src/dp_head.py            private NCM and ridge heads, central and federated, all ε, 10 noise seeds
our_src/zero_shot_22k.py      overlap check with the checkpoint's own 22K head (WordNet-id mapping verified per image)
our_src/common.py             datasets, paths, feature loading
tests/test_dp_head.py         noise calibration vs PLD accountant, sensitivities, spectral flooring
audit/la_lora_audit.md        evidence for the code audit
facts/params.json             numbers quoted from the LA-LoRA paper
results/baseline/*.json       every reported number, per seed
```

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
.venv/bin/python -I our_src/extract_features.py .      # ~1 h on an Apple M3 (MPS), writes features/
.venv/bin/python -I our_src/dp_head.py . tiny          # and: . cifar100
.venv/bin/python -I our_src/zero_shot_22k.py .         # needs the official Tiny-ImageNet archive in data/tiny_official/
.venv/bin/python -I -m pytest tests/test_dp_head.py -v
```

## Limitations

LA-LoRA was not re-run (its numbers are as reported, obtained with the mechanism above), and the study covers one
backbone on two datasets. This started as course work and is being extended into a full study.
