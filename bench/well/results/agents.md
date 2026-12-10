| model | cluster | data | rc | wall (s) | output tokens | input tokens | deliverables | verify.py re-run | score | discovery | outside refs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-Large-3-675B-Instruct-2512 | metis | cte | 0 | 382 | 336 | 824 | none | — | 0/16 | 0/8 | 0 |
| Mistral-Large-3-675B-Instruct-2512 | metis | posix | 0 | 40 | 448 | 674 | none | — | 0/16 | 0/8 | 0 |
| beam-1.0-fp8 | tara | cte | 1 | 759 | 6,714 | 847,493 | none | — | 0/16 | 0/8 | 0 |
| beam-1.0-fp8 | tara | posix | 0 | 295 | 6,693 | 858,034 | none | — | 0/16 | 0/8 | 0 |
| ergo | tara | cte | 124 | 2,723 | — | — | none | — | 0/16 | 0/8 | 0 |
| ergo | tara | posix | 124 | 2,710 | — | — | none | — | 0/16 | 0/8 | 0 |
| gemma-4-31B-it | metis | cte | 0 | 312 | 8,315 | 1,313,168 | verify+answer | 2.47 s | 5/16 | 1/8 | 0 |
| gemma-4-31B-it | metis | posix | 0 | 358 | 2,233 | 231,916 | verify+answer | 10.54 s | 5/16 | 1/8 | 0 |
| google_gemma-4-31B-it-262k | tara | cte | 0 | 248 | 14,375 | 1,271,618 | verify+answer | 1.27 s | 5/16 | 1/8 | 0 |
| google_gemma-4-31B-it-262k | tara | posix | 0 | 136 | 9,726 | 635,564 | verify+answer | fails (1) | 3/16 | 1/8 | 0 |
| gpt-oss-120b | metis | cte | 0 | 243 | 17,460 | 1,493,616 | verify+answer | 0.37 s | 5/16 | 2/8 | 0 |
| gpt-oss-120b | metis | posix | 0 | 342 | 21,818 | 1,144,669 | verify | 14.09 s | 0/16 | 0/8 | 1 |
| inkling-2-small | tara | cte | 0 | 1,994 | 17,574 | 2,222,895 | verify+answer | 55.97 s | 14/16 | 7/8 | 0 |
| inkling-2-small | tara | posix | 0 | 1,380 | 15,302 | 1,687,119 | verify | 150.96 s | 0/16 | 0/8 | 0 |
| inkling-bf16 | tara | cte | 124 | 2,713 | — | — | none | — | 0/16 | 0/8 | 0 |
| inkling-bf16 | tara | posix | 124 | 2,715 | — | — | verify | 4.78 s | 0/16 | 0/8 | 0 |
| mistral-large-4 | tara | cte | 124 | 2,710 | — | — | none | — | 0/16 | 0/8 | 0 |
| mistral-large-4 | tara | posix | 124 | 2,717 | — | — | verify+answer | 345.23 s | 14/16 | 7/8 | 0 |
| mistral-large-4-nvfp4 | minerva | cte | 124 | 2,707 | — | — | verify | fails (1) | 0/16 | 0/8 | 0 |
| mistral-large-4-nvfp4 | minerva | posix | 0 | 1,549 | 87,777 | 4,246,778 | verify+answer | 426.86 s | 14/16 | 7/8 | 0 |
| muse-spark-bf16 | tara | cte | 0 | 707 | 27,189 | 1,868,489 | verify+answer | 25.92 s | 12/16 | 5/8 | 0 |
| muse-spark-bf16 | tara | posix | 0 | 1,189 | 37,956 | 2,763,476 | verify+answer | 70.65 s | 15/16 | 7/8 | 0 |
| nemotron-3-ultra | tara | cte | 0 | 1,187 | 28,245 | 3,543,664 | verify+answer | 16.7 s | 12/16 | 5/8 | 0 |
| nemotron-3-ultra | tara | posix | 0 | 779 | 19,218 | 2,723,268 | verify+answer | 5.28 s | 8/16 | 4/8 | 0 |
| nemotron-35-super-vl | tara | cte | 0 | 1,222 | 66,165 | 5,609,171 | verify+answer | 91.8 s | 13/16 | 6/8 | 0 |
| nemotron-35-super-vl | tara | posix | 0 | 453 | 61,084 | 4,112,014 | verify+answer | 68.55 s | 11/16 | 4/8 | 0 |
| openai_gpt-oss-120b | tara | cte | 0 | 199 | 8,299 | 927,093 | verify+answer | 4.72 s | 7/16 | 1/8 | 0 |
| openai_gpt-oss-120b | tara | posix | 0 | 110 | 9,121 | 397,586 | verify+answer | 20.55 s | 3/16 | 1/8 | 0 |
| openai_gpt-oss-20b | tara | cte | 0 | 186 | 16,076 | 1,060,208 | none | — | 0/16 | 0/8 | 0 |
| openai_gpt-oss-20b | tara | posix | 0 | 167 | 12,339 | 889,222 | verify | fails (1) | 0/16 | 0/8 | 0 |

| model | score cte | score posix | discovery cte | discovery posix | wall cte (s) | wall posix (s) | output tokens cte | output tokens posix |
|---|---|---|---|---|---|---|---|---|
| Mistral-Large-3-675B-Instruct-2512 (metis) | 0/16 | 0/16 | 0/8 | 0/8 | 382 | 40 | 336 | 448 |
| beam-1.0-fp8 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 759 | 295 | 6,714 | 6,693 |
| ergo (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,723 | 2,710 | — | — |
| gemma-4-31B-it (metis) | 5/16 | 5/16 | 1/8 | 1/8 | 312 | 358 | 8,315 | 2,233 |
| google_gemma-4-31B-it-262k (tara) | 5/16 | 3/16 | 1/8 | 1/8 | 248 | 136 | 14,375 | 9,726 |
| gpt-oss-120b (metis) | 5/16 | 0/16 | 2/8 | 0/8 | 243 | 342 | 17,460 | 21,818 |
| inkling-2-small (tara) | 14/16 | 0/16 | 7/8 | 0/8 | 1,994 | 1,380 | 17,574 | 15,302 |
| inkling-bf16 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,713 | 2,715 | — | — |
| mistral-large-4 (tara) | 0/16 | 14/16 | 0/8 | 7/8 | 2,710 | 2,717 | — | — |
| mistral-large-4-nvfp4 (minerva) | 0/16 | 14/16 | 0/8 | 7/8 | 2,707 | 1,549 | — | 87,777 |
| muse-spark-bf16 (tara) | 12/16 | 15/16 | 5/8 | 7/8 | 707 | 1,189 | 27,189 | 37,956 |
| nemotron-3-ultra (tara) | 12/16 | 8/16 | 5/8 | 4/8 | 1,187 | 779 | 28,245 | 19,218 |
| nemotron-35-super-vl (tara) | 13/16 | 11/16 | 6/8 | 4/8 | 1,222 | 453 | 66,165 | 61,084 |
| openai_gpt-oss-120b (tara) | 7/16 | 3/16 | 1/8 | 1/8 | 199 | 110 | 8,299 | 9,121 |
| openai_gpt-oss-20b (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 186 | 167 | 16,076 | 12,339 |
