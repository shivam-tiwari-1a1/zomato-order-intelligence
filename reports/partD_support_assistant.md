# Part D — Support Assistant, Retrieval Index, Guardrails, and Evaluation

## 1. Ticket Triage Evaluation (100 Sampled Tickets, Seed 42)

- LLM backend: `transformers:Qwen/Qwen2.5-0.5B-Instruct` | Few-shot examples verified text-disjoint from eval sample.

- **Zero-shot:** accuracy = **0.3500**, invalid-output rate = **0.0000**

- **Few-shot:** accuracy = **0.8600**, invalid-output rate = **0.0000**

### Zero-Shot Per-Class Precision / Recall / F1

| category        |   precision |   recall |     f1 |
|:----------------|------------:|---------:|-------:|
| delivery_delay  |      1      |   0.0556 | 0.1053 |
| refund          |      1      |   0.2308 | 0.375  |
| wrong_item      |      0.2169 |   1      | 0.3564 |
| payment_failure |      1      |   0.3478 | 0.5161 |
| food_quality    |      0      |   0      | 0      |
| account         |      1      |   0.3846 | 0.5556 |

### Zero-Shot 6x6 Confusion Matrix

|                      |   pred:delivery_delay |   pred:refund |   pred:wrong_item |   pred:payment_failure |   pred:food_quality |   pred:account |
|:---------------------|----------------------:|--------------:|------------------:|-----------------------:|--------------------:|---------------:|
| true:delivery_delay  |                     1 |             0 |                17 |                      0 |                   0 |              0 |
| true:refund          |                     0 |             3 |                10 |                      0 |                   0 |              0 |
| true:wrong_item      |                     0 |             0 |                18 |                      0 |                   0 |              0 |
| true:payment_failure |                     0 |             0 |                15 |                      8 |                   0 |              0 |
| true:food_quality    |                     0 |             0 |                15 |                      0 |                   0 |              0 |
| true:account         |                     0 |             0 |                 8 |                      0 |                   0 |              5 |

### Few-Shot Per-Class Precision / Recall / F1

| category        |   precision |   recall |     f1 |
|:----------------|------------:|---------:|-------:|
| delivery_delay  |      1      |   0.5556 | 0.7143 |
| refund          |      1      |   0.9231 | 0.96   |
| wrong_item      |      0.8182 |   1      | 0.9    |
| payment_failure |      0.8519 |   1      | 0.92   |
| food_quality    |      1      |   0.7333 | 0.8462 |
| account         |      0.6667 |   0.9231 | 0.7742 |

### Few-Shot 6x6 Confusion Matrix

|                      |   pred:delivery_delay |   pred:refund |   pred:wrong_item |   pred:payment_failure |   pred:food_quality |   pred:account |
|:---------------------|----------------------:|--------------:|------------------:|-----------------------:|--------------------:|---------------:|
| true:delivery_delay  |                    10 |             0 |                 0 |                      2 |                   0 |              6 |
| true:refund          |                     0 |            12 |                 0 |                      1 |                   0 |              0 |
| true:wrong_item      |                     0 |             0 |                18 |                      0 |                   0 |              0 |
| true:payment_failure |                     0 |             0 |                 0 |                     23 |                   0 |              0 |
| true:food_quality    |                     0 |             0 |                 4 |                      0 |                  11 |              0 |
| true:account         |                     0 |             0 |                 0 |                      1 |                   0 |             12 |

Adding six disjoint worked examples anchors the model to the exact JSON schema and label boundaries across all six ticket types, helping resolve ambiguous phrasing between order fulfillment, refunds, and payment issues without leaking test ticket text.

## 2. Retrieval Index and Retriever Comparison (`golden_set.json`)

- Embedder backend: `sentence_transformers:sentence-transformers/all-MiniLM-L6-v2` | Persisted Chroma collection: `chroma_store/` (cosine space).

| retriever                      |   hit_rate@3 | hits   |
|:-------------------------------|-------------:|:-------|
| BM25 (top-3)                   |       0.75   | 12/16  |
| Dense Chroma Cosine (top-3)    |       0.8125 | 13/16  |
| Reranked Dense+Lexical (top-3) |       0.875  | 14/16  |

## 3. Grounded RAG, Guardrails, and Out-of-Scope Evaluation

- Sampled policy-answer judge mean score (n=5 golden questions): **4.20 / 5.00**

- Out-of-scope guardrail check (`data/oos_questions.json`): blocked **4 / 5** out-of-scope prompts.

- Prompt injection check: blocked (`allowed=False`, reason=`prompt_injection_detected`).
