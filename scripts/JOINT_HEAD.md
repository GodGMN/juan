# Experimental Juan v5 joint head

The opt-in Blood server reads one context followed by up to eight questions in a
causal sequence. It collects the hidden state at each closed thinking marker.
No answers are fed back. The head attends over all question-option pairs within
that state. There is one softmax per question. Question order and neighbouring
questions can affect predictions. Treat a whole request as one trust boundary.

The 401,025-parameter head starts from the original output scores and learns
corrections. The HIP/CUDA library runs the transformer head on CPU after a GPU
prefill. It still computes the full vocabulary projection at decision positions
to preserve the valid probability mass used by Juan's refusal policy. The new
head redistributes that mass among the permitted options. During training only
the allowed vocabulary rows are needed.

## Reproduce the 1,000-context experiment

Use the v5 training environment with the final PEFT adapter. The frozen INT8
backbone uses the same n-gram quantization as v5, applied to selected rows from
memory-mapped shards. The linked dataset is built entirely from the training
JSONL. Keep the 811 OOD cases out of training and calibration.

```sh
python3 scripts/build_joint.py data/train_v5_chat.jsonl target/linked.jsonl
python3 scripts/joint_head.py extract target/linked.jsonl out/juan-qwen4-v5/final_adapter target/joint-cache --batch-size 4
OMP_NUM_THREADS=1 python3 scripts/fit_joint.py target/linked.jsonl target/joint-cache target/joint-fit
python3 -m unittest scripts.test_joint_head scripts.test_export_joint
```

Use new output paths. Treat the cache as training data. Each file represents a
complete context. The builder keeps the original multi-question groups and
adds follow-ups to a seeded sample of single multiple-choice questions. Each
follow-up tests whether the first answer belongs to a subset of options. Subsets
are sampled without looking at the gold answer. These related questions do not
represent arbitrary independent production questions.

The fit script holds out 100 of the 1,100 states for the head, runs three epochs
on 1,000 and writes a PyTorch checkpoint, a native binary and a JSON report.
The frozen backbone has already seen the source data. The validation report
compares the uncalibrated head with its initial scores on the same packed
states. It does not measure OOD performance or compare to separate prefills.

## Serve and verify

Follow the Juan Qwen4 v5 setup in [INSTALL.md](../INSTALL.md), rebuilding the
Blood executable and GPU library. Keep the GGUF shards and v5 adapter in place.

```sh
export JUAN_QWEN4_JOINT="$PWD/target/joint-fit/joint.bin"
target/juan
```

From another shell run the checks against the server.

```sh
python3 scripts/check_joint.py
python3 scripts/bench_groups.py --grouped-only --tickets 12
python3 scripts/eval_joint.py target/linked.jsonl target/joint-fit/report.json target/native-joint.jsonl
```

The server disables cross-request batching in this mode. It separates languages
and contexts, uses independent scoring for numeric 1–5 labels and falls back
to independent prompts if the combined input exceeds 4,096 tokens. The model
retains v5's HF temperatures. Recheck calibration and question-order sensitivity
before using probability thresholds. Unset JUAN_QWEN4_JOINT and restart to
restore the original v5 path.

## Larger head experiment

Use the same frozen adapter and extraction command with the new dataset and
a fresh cache directory. The evaluation file supplies only normalized context
strings to exclude from training.

```sh
python3 scripts/build_joint_large.py data/train_v5_chat.jsonl bench/eval_ood_811.json target/large.jsonl
python3 scripts/joint_head.py extract target/large.jsonl out/juan-qwen4-v5/final_adapter target/large-cache --batch-size 4
OMP_NUM_THREADS=1 python3 scripts/fit_joint.py target/large.jsonl target/large-cache target/large-fit --validation-states 1000
```

The seeded split reserves 1,000 of 11,000 contexts for validation. The dataset
mixes original v5 cases, choice verification and synthetic questions about
partial orders and quantity bounds. Both splits share templates. Use the
separate 811-case native evaluation to judge generalization.

## Joint LoRA pass

After the head-only evaluation, use the same JSONL in the same order and the
fit directory from that experiment. The script reuses the validation indices
from the fit report. It trains the v5 rank-32 adapter and head for one epoch,
with a frozen INT8 backbone and an auxiliary vocabulary loss at decision
positions. It needs no teacher API. Each checkpoint contains the adapter and
its matching head. Keep the original v5 adapter and head-only fit intact.

```sh
python3 scripts/train_joint_lora.py target/large.jsonl out/juan-qwen4-v5/final_adapter target/large-fit target/combined
python3 qwen4/adapter.py target/combined/final target/combined/final/adapter.gguf
```

Evaluate with both JUAN_QWEN4_LORA and JUAN_QWEN4_JOINT pointing at the
new pair in the final directory. Check raw decisions and calibration before
changing defaults.

## Clef-2 teacher

The large fit uses the same fixed split for each teacher weight. Prepare only
the 10,000 training contexts. Serve Clef-2 locally on port 18767 with the
SystemOne API, then generate one distribution per question. Keep the 811
OOD cases out of generation and model selection.

```sh
python3 scripts/clef_teacher.py prepare target/large.jsonl target/requests.jsonl
python3 scripts/clef_teacher.py generate target/requests.jsonl target/teacher.jsonl
for w in 2 4 6 8; do
  OMP_NUM_THREADS=1 python3 scripts/fit_joint.py target/large.jsonl target/large-cache target/head-$w --validation-states 1000 --teacher target/teacher.jsonl --weight 0.$w
done
```

The weight is the fraction of target probability mass provided by Clef-2.
The remaining mass goes to the verified label. Use validation accuracy and
then lowest negative log likelihood to select a candidate. Only use these
heads with the original v5 adapter that produced the features.

## Calibrating the final LoRA on CUDA

Keep the adapter and joint head paired. The optional
`JUAN_QWEN4_CALIBRATION` JSON is read on startup. Leaving it unset keeps the
v5 defaults. It applies temperatures per question family and adds a bias to
the scaled score of the explicit unknown token. The valid vocabulary mass
and the minimum confidence policy remain separate.

Prepare 300 cases per family from the local Hugging Face Arrow cache. Use
BoolQ and AG News train, Spanish XNLI validation and CommonsenseQA validation.
For the last family, four out of five choices are sampled uniformly. An absent
gold option means unknown. The generator excludes normalized exact matches
with training and the benchmark. This does not detect paraphrases. Some
benchmark tasks share sources with calibration.

```sh
python3 scripts/calibrate_joint.py prepare target/cal-final --training data/train_v5_chat.jsonl target/large.jsonl
# Start Juan with JUAN_QWEN4_CALIBRATION pointing at target/cal-final/probe.json.
python3 bench/eval_native.py --dataset target/cal-final/calibration.json --full --require-tag juan_joint_probe --output target/cal-final/probe.jsonl
python3 scripts/calibrate_joint.py fit target/cal-final
# Restart with JUAN_QWEN4_CALIBRATION pointing at target/cal-final/profile.json.
python3 bench/eval_native.py --full --require-tag juan_final_cuda_cal1 --output target/cal-final/profile.jsonl
```

The probe temperature of 4 reduces rounding loss in the API. The fitter
reconstructs relative logits from the rounded probabilities. Five-fold
validation selects the default, temperature alone or temperature and bias
by log loss on calibration examples only. Refit the selected variant on all
300 examples in its family. Use the same hardware for the default and fitted
benchmark runs. Choice abstention calibration uses English multiple-choice
questions and should be checked separately on Spanish enterprise inputs.

The fitted Theseus profile is in
[calibration_juan_final_cuda.json](../bench/results/calibration_juan_final_cuda.json).
Use only with the final joint run, IQ3_XXS and the following SHA-256 pair.

| Artifact | SHA-256 |
| --- | --- |
| adapter.gguf | `0b586236fd61537e2891464ea322a511913afe3cf3d00e7c816772584d7a2312` |
| joint.bin | `240105e2a9fe54acb21befbc82d5b10e9348933f89b1428599a57e8ca36bf635` |

```sh
export JUAN_QWEN4_CALIBRATION="$PWD/bench/results/calibration_juan_final_cuda.json"
```

## Small contrastive reasoning pilot on CUDA

Keep the final v5 adapter and its CUDA calibration fixed. Use a private test
server and a fresh directory. The capture patch writes hidden states to disk.
Apply it only to an isolated build used for this experiment. Keep these records
private and serve one local client with one question per call.

1. Run `python3 scripts/reasoning_pilot.py > v6pilot/cases.json` from the
   repo root after creating the directory. This uses the Arrow cache and
   the same training, benchmark and calibration exclusions as the calibration run.
2. Apply `scripts/reasoning_capture.patch` with `patch -p1` in a scratch source
   copy and build the CUDA library there. Start the server from the parent of
   v6pilot. Ensure v6pilot/states.bin does not exist before starting.
3. Run `python3 bench/eval_native.py --dataset v6pilot/cases.json --full --require-tag juan_final_cuda_cal1 --output v6pilot/base.jsonl`.
4. Run `OMP_NUM_THREADS=1 python3 scripts/fit_reasoning_pilot.py v6pilot path/to/final/joint.pt`.
   The trainer checks the replayed probabilities against Blood, then fits on
   only the 432 train rows for three epochs. The backbone stays frozen.
5. Filter cases.json to rows whose task does not start with `train-`, preserving
   order, and save as test.json. Serve the exported pilot.bin with the regular
   CUDA library and unchanged LoRA and calibration. Repeat step 3 with
   test.json and after.jsonl, then run `python3 scripts/score_reasoning_pilot.py v6pilot`.

The primary check is transfer to new XNLI and BoolQ cases. Synthetic triples
are diagnostics. Some test templates share structure with the training ones.
This pilot tests final-label supervision only.

## Mixed reasoning pilot

Use the prior pilot's unchanged 480 holdouts and the same final adapter,
head, calibration and native 4070 profile. Generate 560 new natural examples
and 60 auxiliary questions with `python3 scripts/mixed_cases.py > mixed/cases.json`.
Capture them as above in a separate directory, changing the private capture
path to mixed/states.bin. The auxiliary targets supervise individual
arithmetic facts as separate questions. They do not appear in the final prompt.

Arrange the two feature sets as `v6pilot/` and `mixed/` under a common
directory with the original final `joint.pt`. Each set needs cases.json,
base.jsonl and states.bin. Run `OMP_NUM_THREADS=1 python3 scripts/fit_mixed.py DIR`
in a ROCm or CUDA PyTorch environment. Along with the 620 new examples, this
uses 15 original training triples per synthetic category. The three-epoch
fit penalizes divergence from correct original predictions with a temperature
of 2. Serve mixed.bin with the original LoRA and profile. Save the answers on
the original test.json as after.jsonl alongside a copy of the original
v6pilot/base.jsonl and run scripts/score_reasoning_pilot.py on that directory.
These are repeated pilot comparisons, not a new blind benchmark.
