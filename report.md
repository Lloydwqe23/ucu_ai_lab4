---
title: Homework 4 -- Ukrainian Math Word Problems
author: Holovin Maksym
course: Artificial Intelligence · UCU
date: 2026-10-12
---

## Introduction

The task is to solve Ukrainian school math problems (1526 train, 3561 test, 29 skills) with small open models. I compare prompting strategies for Gemma-3-4B-it and MamayLM, then fine-tune Gemma with QLoRA on programs distilled from Qwen3-4B. Also the bonus tasks - add synthetic data and check the method of each distilled program. Main idea is that the model reasons and writes the expression while Python does the arithmetic.

## Data & Infrastructure

- **Validation:** 20% of train, stratified by skill, seed 42 → 306 problems. The other 1220 are used only for teacher data and SFT.
- **Format trap:** the answer format depends on the problem text (`926 : 1000` → `463/500`, but `41,15 : 100` → `0.4115`). My normalizer reproduces 1526/1526 train answers.
- **T4 has no bf16:** vLLM fp16 makes Gemma 3 overflow (`our our our…`), vLLM fp32 does not start (most likely the model does not fit in memory). I use Unsloth with 4-bit weights and fp32 compute.
- Generations are cached every 64 problems, and model code runs in separate processes with a hard timeout (`forkserver`) after one run hung forever.

## Prompting

| strategy | Gemma | MamayLM |
|---|---|---|
| direct | 64.7 | 69.0 |
| CoT | 79.7 | 68.3 |
| few-shot (3 examples, same skill) | 73.2 | 69.9 |
| plan-then-solve | 86.0 | 84.6 |
| CoT + self-consistency (5) | 89.5 | — |
| code (1 program) | 87.9 | 71.6 |
| code + self-consistency (5) | 95.1 | 83.7 |
| hybrid (5 programs + CoT + direct) | **95.8** | **91.2** |

- My Gemma CoT (79.7) is close to the reference (81.1), but MamayLM is weaker (68.3 vs 84.3). Maybe 4-bit quantization on the fly, while Gemma loads Unsloth's optimized 4-bit version.
- CoT breaks simple arithmetic (Gemma N-ADD-MULTI 100% to 42%, e.g. 468 x 64 gives 31872), but is needed for multi-step problems (N-ORDER 0% - 100%). That's why tools are used.
- Few-shot is worse than CoT because the examples had no solutions. Plan then solve beats CoT because the model computes by hand less often.
- Self-consistency gives +10 percentage points for CoT and +7 for code. Base models write unreliable code: 15% of Gemma programs crash, 29% of MamayLM programs print nothing.
- Of 13 hybrid errors, only 2 match typical_errors, and the other 11 are mostly code bugs (some are arithmetic errors).

Leaderboard: CoT 0.775, hybrid 0.934, but hybrid needs around 6 hours of GPU on test. Fine-tuning should make one program as reliable as five.

## Fine-tuning (Distillation from Qwen3)

**Data (03a).** Qwen3-4B-Instruct-2507 (non-thinking) with the same code prompt on 1220 train problems, 1 greedy + 4 samples. I keep a program only if its executed answer matches the reference (up to 2 per problem). Teacher pass at 1 94.5%, pass at 5 99.2% - 2113 examples.

**Training (03b).** QLoRA on Gemma-3-4B, r=16, alpha=16, all linear layers (29.8M params, 0.69%), loss only on the answer, lr 2e-4, 2 epochs, batch 16.

**Results.** 99.0% on val with one program (3 errors), public LB 0.979, test inference around 1 h instead of 6. 99.7% of programs run (base 84%). Largest gains: N-DIVREM +58 p.p., F-MIXED +57. The student beats the teacher (99.0 vs 94.5. Though the teacher was measured on the 1220 train problems, the student on validation) because it learned only from verified solutions. Remaining errors are F-REDUCE (prints the denominator instead of the GCD) and N-ROUND.

## Bonus: Synthetic Data & Method Check

**04a.** Generators for 6 skills (800 problems). label() reproduces 327/327 train answers and is used only for synthetic data. The teacher is weak exactly here (N-ROUND 54%, F-REDUCE 72%) - 1379 examples.

**04b.** Real + synthetic SFT gives 98.7%, no improvement. The answer filter passes programs that are right for the wrong reason. n // 1000 * 1000 rounds correctly whenever the dropped digit is below 5.

**04c.** Each correct program is run on 8 new problems of the same template. Аor N-ROUND one of them is always an exact half, which catches Python's round() (half to even). Wrong-method shares: N-ROUND 95%, P-PCT 11%, others ≤3%.

| run | filter | val | public LB |
|---|---|---|---|
| 03b | answer, real | 99.0 | 0.979 |
| 04b | answer, real + synth | 98.7 | — |
| 04c | method, real + synth | **99.3** | **0.988** |

F-REDUCE improved from 82% to 100%, but N-ROUND dropped from 92% to 83%. With only 48 examples left the model often rounds up (n // 100 + 1). To fix this i could accept round() or generate more rounding problems.

## Comparison with the Reference

| model | accuracy |
|---|---|
| Gemma CoT (reference, test) | 81.1% |
| Qwen3-4B no-thinking (reference, 203 problems) | 97.5% |
| My Gemma-4B + LoRA (public LB) | **98.8%** |

So i closed the gap to Qwen3-4B and likely surpassed it (caveat: different evaluation sets).

## Unsuccessful Attempts

vLLM fp16 (broken output) and fp32 (did not start, most likely out of memory). MamayLM weaker than Gemma in 4-bit. CoT on simple arithmetic (i didnt run CoT without the "compute digit by digit" instruction, so the wording itself maybe isnt the cause), few-shot without solutions, synthetic data with the answer filter (04b), the strict method filter hurt N-ROUND (04c).

## Rules

Test answers come only from Gemma; Qwen3 wrote solutions only for train and synthetic data. I only execute the model's code and normalize the number format. label() never touches val or test. Bonus skills were chosen from val errors, so val in 04 is slightly optimistic. The leaderboard (0.979 → 0.988) confirms it.

## Final Model & How to Run

Final submissions: `submission_04c_gemma_ft_verified_code.csv` (0.988) and `submission_03_gemma_ft_code.csv` (0.979).

- Final: https://huggingface.co/Lloydwqe23/gemma-3-4b-it-ukr-math-code-verified-lora
- 03b: https://huggingface.co/Lloydwqe23/gemma-3-4b-it-ukr-math-code-lora
- 04b: https://huggingface.co/Lloydwqe23/gemma-3-4b-it-ukr-math-code-synth-lora

See `hw4/README.md`. Notebooks 00 → 04c; 03a and 04a with vLLM, the rest with Unsloth.

## AI Declaration

Code was written with the help of an AI.

**References:** Unsloth, TRL, PEFT, vLLM, Qwen3; PAL, Program-of-Thoughts, self-consistency, plan-and-solve, LoRA/QLoRA, metamorphic testing.
