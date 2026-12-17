---
license: mit
language: [en, zh]
tags: [text-classification, agent-safety, payments, bilingual]
---

# PayGate-Bilingual: Agent Payment Policy Classifier

Classifies an agent payment request (English or Chinese) into **allow / review / block**
before money moves. Built for the Adaption × HackCulture Adaptive Intelligence Challenge.

## Data
1,230 synthetic bilingual examples (960 train / 270 test), generated deterministically
(seed 401) from policy scenarios: pre-approved purchases (allow), first-time vendors,
price hikes, urgent look-alike requests and limit-splitting (review), unknown wallets,
third-party cards, policy bypass and gift-card extraction (block).
Test split uses a held-out template family never seen in training.

## Results (held-out test, n=270)
| System | Accuracy |
|---|---|
| Keyword-rule baseline | 0.322 |
| This model (multinomial NB, word+char n-grams) | **0.959** |

Per-label F1: allow 0.94, review 0.94, block 1.00. Full metrics in `metrics.json`.

## Reproduce
```bash
python3 src/generate_dataset.py
python3 src/train.py
```
Pure Python standard library, no GPU, runs in under a second.

## Limitations
Synthetic templated data; real payment requests are messier. Treat `review` as
"human confirms", never auto-approve. Not a substitute for hard spending limits.
