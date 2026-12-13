# HW4 · code

Results and methodology are in the report (`report.md` in the repository root).
Final model: [gemma-3-4b-it-ukr-math-code-verified-lora](https://huggingface.co/Lloydwqe23/gemma-3-4b-it-ukr-math-code-verified-lora).

## Layout
```
utils.py     data, val split, answer normalisation, execution of model code, evaluation, submission
llm.py       generation (vLLM for the teacher, Unsloth for Gemma), cached generation
prompts.py   prompts: direct, CoT, few-shot, plan-then-solve, code
synth.py     synthetic problem generators and the method check (04 only)
notebooks/   00 → 01 → 02 → 03a → 03b → 04a → 04b → 04c
outputs/     val_ids.csv (fixed val split), results.csv (all val results)
```

## How to run (Google Colab, T4)
1. Copy this folder to `MyDrive/hw4/`; put `train.csv`, `test.csv`, `sample_submission.csv` into `hw4/data/`.
2. Add `HF_TOKEN` (Gemma licence accepted, write access) to Colab Secrets.
3. Run the notebooks in order, each in a fresh runtime:
   - `00`: CPU;
   - `03a`, `04a`: vLLM (Qwen3 teacher);
   - all others: Unsloth.
4. Generations are cached in `outputs/gens/`, so a notebook resumes after a disconnect.
   Submissions are written to `outputs/submission_*.csv`.