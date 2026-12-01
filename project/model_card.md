# Model Card: baseline NPC line generator

## Model
Character-level decoder-only Transformer (GPT) written from scratch in PyTorch (`src/model.py`): 4 layers, 4 heads, d_model 192, context 192 tokens, weight tying, dropout 0.2, **1,832,832 parameters**. Input: three label tokens (personality, action, relationship) and a separator; output: the NPC's line character by character until `<eos>`. File: `models/baseline.pt` (FP32, 7.35 MB).

## Intended use
Baseline of a course project: a small, local generator of short reactive NPC lines for games, to be compressed (INT8, distillation) to ≤ 5 MB and ≤ 50 ms per token on a laptop CPU. Not intended for players or production as it is.

## Training
Pilot teacher dataset (see `data_card.md`): 1,685 training lines. AdamW (lr 1e-3, warm-up 100 steps, cosine to 1e-4, weight decay 0.1), batch 64, gradient clipping 1.0, loss only on characters and `<eos>`. Early stopping on validation loss (patience 6 × 100 steps): best at step 1,300, stopped at step 1,900. Seed 42. Run logged with MLflow (`mlruns/`) and in `results/train_history.csv`.

## Evaluation (`metrics.json`)
- Perplexity per character: test_seen 4.43, test_unseen 4.34 (with wrong labels 4.71 / 4.61).
- Condition accuracy of 1,200 generated lines (classifier trained on the teacher data; its accuracy on real teacher lines is the upper bound: 0.47 / 0.45 / 0.47): personality 0.38, action 0.15, relationship 0.40 for seen combinations; 0.26 / 0.14 / 0.43 for unseen combinations.
- Distinct-2 0.61 (teacher 0.67), no repeated trigrams, no copies of training lines.
- Latency 1.30 ms per token (1 thread, batch 1, KV cache) in the Linux ARM VM on a MacBook.

## Limitations
- Many generated lines are ungrammatical or contain misspelled words; the dataset (about 86,000 training characters) is too small for a character-level model to learn spelling well.
- Follows the player's action poorly (0.15 vs chance 0.10).
- Overfits after about 1,300 steps.
- Size limit not met in FP32 (7.35 MB > 5 MB).
- Inherits the teacher's style and stereotypes (see data card). Output is not filtered; it could produce offensive lines in a real game.
