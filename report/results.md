## Perplexity

| model | Urdu val | English (FineWeb) | English (WikiText-2) |
|---|---|---|---|
| base | 16.39 | 20.56 | 16.77 |
| instruct | 17.67 | 22.07 | 18.24 |
| cpt-u100 | 6.39 | 24.67 | 20.29 |
| cpt-u75 | 6.82 | 20.83 | 17.77 |
| cpt-u50 | 7.35 | 20.49 | 17.39 |

## Judge scores (google/gemini-3.8-flash)

| system | subset | task | fluency | language | overall | right language | chrF |
|---|---|---|---|---|---|---|---|
| base | all | 1.283 | 1.45 | 2.683 | 1.806 | 0.633 | 3.71 |
| base | urdu | 1.033 | 1.167 | 2.4 | 1.533 | 0.6 | 5.59 |
| base | english | 1.533 | 1.733 | 2.967 | 2.078 | 0.667 | 2.72 |
| base | qa_ur | 1.0 | 1.0 | 1.6 | 1.2 | 0.9 |  |
| base | qa_en | 1.6 | 1.1 | 3.4 | 2.033 | 0.9 |  |
| base | sum_ur | 1.1 | 1.5 | 3.5 | 2.033 | 0.7 |  |
| base | sum_en | 2.0 | 2.9 | 3.8 | 2.9 | 0.8 |  |
| base | tr_en_ur | 1.0 | 1.0 | 2.1 | 1.367 | 0.2 | 5.59 |
| base | tr_ur_en | 1.0 | 1.2 | 1.7 | 1.3 | 0.3 | 2.72 |
| instruct | all | 2.033 | 2.767 | 3.75 | 2.85 | 0.833 | 7.57 |
| instruct | urdu | 1.033 | 1.567 | 3.333 | 1.978 | 0.933 | 7.45 |
| instruct | english | 3.033 | 3.967 | 4.167 | 3.722 | 0.733 | 7.61 |
| instruct | qa_ur | 1.0 | 1.0 | 3.1 | 1.7 | 1.0 |  |
| instruct | qa_en | 4.0 | 5.0 | 5.0 | 4.667 | 1.0 |  |
| instruct | sum_ur | 1.1 | 2.5 | 3.4 | 2.333 | 0.8 |  |
| instruct | sum_en | 4.1 | 5.0 | 5.0 | 4.7 | 1.0 |  |
| instruct | tr_en_ur | 1.0 | 1.2 | 3.5 | 1.9 | 1.0 | 7.45 |
| instruct | tr_ur_en | 1.0 | 1.9 | 2.5 | 1.8 | 0.2 | 7.61 |
| instruct-bilingual | all | 1.233 | 1.6 | 3.083 | 1.972 | 0.55 | 8.64 |
| instruct-bilingual | urdu | 1.033 | 1.333 | 4.6 | 2.322 | 1.0 | 13.29 |
| instruct-bilingual | english | 1.433 | 1.867 | 1.567 | 1.622 | 0.1 | 5.53 |
| instruct-bilingual | qa_ur | 1.0 | 1.1 | 4.8 | 2.3 | 1.0 |  |
| instruct-bilingual | qa_en | 1.1 | 1.1 | 1.0 | 1.067 | 0.0 |  |
| instruct-bilingual | sum_ur | 1.1 | 1.5 | 4.3 | 2.3 | 1.0 |  |
| instruct-bilingual | sum_en | 2.2 | 2.6 | 2.2 | 2.333 | 0.3 |  |
| instruct-bilingual | tr_en_ur | 1.0 | 1.4 | 4.7 | 2.367 | 1.0 | 13.29 |
| instruct-bilingual | tr_ur_en | 1.0 | 1.9 | 1.5 | 1.467 | 0.0 | 5.53 |
| sft-direct | all | 2.35 | 3.717 | 4.883 | 3.65 | 0.983 | 32.79 |
| sft-direct | urdu | 1.4 | 2.667 | 4.767 | 2.944 | 0.967 | 16.32 |
| sft-direct | english | 3.3 | 4.767 | 5.0 | 4.356 | 1.0 | 49.16 |
| sft-direct | qa_ur | 1.6 | 3.1 | 4.8 | 3.167 | 0.9 |  |
| sft-direct | qa_en | 3.8 | 4.9 | 5.0 | 4.567 | 1.0 |  |
| sft-direct | sum_ur | 1.5 | 3.0 | 4.5 | 3.0 | 1.0 |  |
| sft-direct | sum_en | 3.5 | 4.7 | 5.0 | 4.4 | 1.0 |  |
| sft-direct | tr_en_ur | 1.1 | 1.9 | 5.0 | 2.667 | 1.0 | 16.32 |
| sft-direct | tr_ur_en | 2.6 | 4.7 | 5.0 | 4.1 | 1.0 | 49.16 |
| sft-cpt-u75 | all | 2.467 | 4.2 | 4.95 | 3.872 | 0.967 | 41.04 |
| sft-cpt-u75 | urdu | 1.433 | 3.6 | 4.9 | 3.311 | 0.933 | 21.71 |
| sft-cpt-u75 | english | 3.5 | 4.8 | 5.0 | 4.433 | 1.0 | 62.05 |
| sft-cpt-u75 | qa_ur | 1.6 | 3.7 | 4.8 | 3.367 | 0.8 |  |
| sft-cpt-u75 | qa_en | 3.8 | 4.8 | 5.0 | 4.533 | 1.0 |  |
| sft-cpt-u75 | sum_ur | 1.5 | 4.0 | 4.9 | 3.467 | 1.0 |  |
| sft-cpt-u75 | sum_en | 3.4 | 4.6 | 5.0 | 4.333 | 1.0 |  |
| sft-cpt-u75 | tr_en_ur | 1.2 | 3.1 | 5.0 | 3.1 | 1.0 | 21.71 |
| sft-cpt-u75 | tr_ur_en | 3.3 | 5.0 | 5.0 | 4.433 | 1.0 | 62.05 |
| sft-cpt-u100 | all | 2.533 | 4.067 | 4.917 | 3.839 | 0.983 | 43.34 |
| sft-cpt-u100 | urdu | 1.633 | 3.267 | 4.833 | 3.244 | 0.967 | 25.63 |
| sft-cpt-u100 | english | 3.433 | 4.867 | 5.0 | 4.433 | 1.0 | 61.7 |
| sft-cpt-u100 | qa_ur | 1.9 | 3.5 | 4.7 | 3.367 | 0.9 |  |
| sft-cpt-u100 | qa_en | 3.9 | 4.8 | 5.0 | 4.567 | 1.0 |  |
| sft-cpt-u100 | sum_ur | 1.5 | 3.2 | 4.8 | 3.167 | 1.0 |  |
| sft-cpt-u100 | sum_en | 3.1 | 4.9 | 5.0 | 4.333 | 1.0 |  |
| sft-cpt-u100 | tr_en_ur | 1.5 | 3.1 | 5.0 | 3.2 | 1.0 | 25.63 |
| sft-cpt-u100 | tr_ur_en | 3.3 | 4.9 | 5.0 | 4.4 | 1.0 | 61.7 |
| sft-cpt-u50 | all | 2.55 | 3.95 | 4.933 | 3.811 | 0.967 | 36.51 |
| sft-cpt-u50 | urdu | 1.567 | 3.167 | 4.867 | 3.2 | 0.933 | 19.11 |
| sft-cpt-u50 | english | 3.533 | 4.733 | 5.0 | 4.422 | 1.0 | 54.65 |
| sft-cpt-u50 | qa_ur | 2.2 | 3.6 | 4.8 | 3.533 | 0.8 |  |
| sft-cpt-u50 | qa_en | 3.5 | 4.7 | 5.0 | 4.4 | 1.0 |  |
| sft-cpt-u50 | sum_ur | 1.3 | 3.3 | 4.8 | 3.133 | 1.0 |  |
| sft-cpt-u50 | sum_en | 3.9 | 4.5 | 5.0 | 4.467 | 1.0 |  |
| sft-cpt-u50 | tr_en_ur | 1.2 | 2.6 | 5.0 | 2.933 | 1.0 | 19.11 |
| sft-cpt-u50 | tr_ur_en | 3.2 | 5.0 | 5.0 | 4.4 | 1.0 | 54.65 |

- cpt-u100: 976 steps, batch 16, lr 0.0002, rank 64, fp16, 41.4 min

- cpt-u50: 976 steps, batch 16, lr 0.0002, rank 64, fp16, 38.6 min

- cpt-u75: 976 steps, batch 16, lr 0.0002, rank 64, fp16, 38.8 min

- sft-cpt-u100: 1837 steps, batch 16, lr 0.0002, rank 32, fp16, 36.8 min

- sft-cpt-u50: 1837 steps, batch 16, lr 0.0002, rank 32, fp16, 36.9 min

- sft-cpt-u75: 1837 steps, batch 16, lr 0.0002, rank 32, fp16, 38.6 min

- sft-direct: 1837 steps, batch 16, lr 0.0002, rank 32, fp16, 38.3 min
