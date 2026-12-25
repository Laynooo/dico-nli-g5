# 結果總表（自動產生：`python scripts/summary.py`）

同一設定不同 seed 的 dev 分數：平均 ± 樣本標準差。依 wF1 平均排序。「差異」= 和同名 config 最常見設定不同的參數（用 --set 改過的 run）。

## track1

| config | 差異 | 模型 | train tracks | 對稱推論 | n | seeds | wF1 | SoftCons | HardCons |
|---|---|---|---|---|---:|---|---:|---:|---:|
| ens_e1_translate_en |  | ensemble |  | ? | 1 | ? | 0.8350 ± – | 0.8917 ± – | 0.8556 ± – |
| ens_final_e2 |  | ensemble |  |  | 1 | ? | 0.8307 ± – | 0.8953 ± – | 0.8556 ± – |
| translate_en |  | hf_translate_en | 1,2,3,4 |  | 3 | 42,43,44 | 0.8298 ± 0.0126 | 0.8905 ± 0.0021 | 0.8508 ± 0.0075 |
| translate_en | translation_cache=/content/dai_recovery/translation_cache_nllb1.3B.json | hf_translate_en | 1,2,3,4 |  | 3 | 42,43,44 | 0.8298 ± 0.0126 | 0.8905 ± 0.0021 | 0.8508 ± 0.0075 |
| ens_final_e1 |  | ensemble |  |  | 1 | ? | 0.8288 ± – | 0.8953 ± – | 0.8556 ± – |
| ens_mdeberta_flan_multi |  | ensemble |  | ? | 1 | ? | 0.8265 ± – | 0.9025 ± – | 0.8556 ± – |
| hf_cross_encoder_wang_ensemble |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8247 ± – | 0.8953 ± – | 0.8520 ± – |
| mdeberta_multi_lang | lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8246 ± – | 0.8773 ± – | 0.8375 ± – |
| ens_mdeberta_multi_lang_3seed_cons01 |  | ensemble |  | ? | 1 | ? | 0.8204 ± – | 0.8917 ± – | 0.8448 ± – |
| lang3_sym |  | ensemble |  | ? | 1 | ? | 0.8188 ± – | 0.8989 ± – | 0.8484 ± – |
| mdeberta | lr=1e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8178 ± – | 0.8628 ± – | 0.8195 ± – |
| ens_mdeberta_multi_lang_3seed |  | ensemble |  | ? | 1 | ? | 0.8174 ± – | 0.8736 ± – | 0.8303 ± – |
| lang3_plain |  | ensemble |  | ? | 1 | ? | 0.8174 ± – | 0.8736 ± – | 0.8303 ± – |
| llm_lora |  | hf_llm_lora | 1,2,3,4 |  | 1 | 42 | 0.8170 ± – | 0.8123 ± – | 0.7906 ± – |
| mdeberta_cons05 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.8161 ± – | 0.8736 ± – | 0.8339 ± – |
| mdeberta_flip |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.8145 ± – | 0.8592 ± – | 0.8159 ± – |
| mdeberta_cons01 | lr=3e-05 | hf_cross_encoder | 1,2,3,4 | ✓ | 2 | 42,43 | 0.8133 ± 0.0024 | 0.8899 ± 0.0076 | 0.8412 ± 0.0052 |
| mdeberta_multi_lang |  | hf_cross_encoder | 1,2,3,4 |  | 3 | 42,43,44 | 0.8122 ± 0.0039 | 0.8604 ± 0.0110 | 0.8183 ± 0.0166 |
| mdeberta_flip |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8120 ± – | 0.8195 ± – | 0.7798 ± – |
| mdeberta |  | hf_cross_encoder | 1,2,3,4 |  | 6 | 42,43,44 | 0.8110 ± 0.0023 | 0.8730 ± 0.0136 | 0.8249 ± 0.0071 |
| neg_ens_plain |  | neg_threshold |  |  | 1 | ? | 0.8106 ± – | 0.9206 ± – | 0.8700 ± – |
| mdeberta_nli |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8104 ± – | 0.8700 ± – | 0.8231 ± – |
| mdeberta | epochs=3 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8099 ± – | 0.8448 ± – | 0.7978 ± – |
| mdeberta_cons05 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8096 ± – | 0.8339 ± – | 0.8051 ± – |
| mdeberta_t1 |  | hf_cross_encoder | 1 |  | 1 | 42 | 0.8094 ± – | 0.8592 ± – | 0.8159 ± – |
| mdeberta | lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 2 | 42 | 0.8071 ± 0.0050 | 0.8664 ± 0.0000 | 0.8213 ± 0.0025 |
| mdeberta | lr=2e-05 | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.8053 ± – | 0.8953 ± – | 0.8375 ± – |
| mdeberta_cons01 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8041 ± – | 0.8809 ± – | 0.8231 ± – |
| mdeberta_consistency |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 44 | 0.8040 ± – | 0.9097 ± – | 0.8339 ± – |
| mdeberta_cons10 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8038 ± – | 0.8520 ± – | 0.8014 ± – |
| mdeberta_cons10 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.8028 ± – | 0.8664 ± – | 0.8123 ± – |
| mdeberta_cons01 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.8023 ± – | 0.9061 ± – | 0.8412 ± – |
| mdeberta | epochs=3, lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.8001 ± – | 0.8448 ± – | 0.7942 ± – |
| neg_ens_sym |  | neg_threshold |  | ✓ | 1 | ? | 0.7937 ± – | 0.9495 ± – | 0.8845 ± – |
| mdeberta | epochs=3, lr=1e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7925 ± – | 0.8628 ± – | 0.8159 ± – |
| hf_seq2seq_flan_multi |  | hf_seq2seq | 1,2,3,4 |  | 1 | 42 | 0.7774 ± – | 0.8339 ± – | 0.7762 ± – |
| xlmr_large |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7735 ± – | 0.8484 ± – | 0.7834 ± – |
| hf_seq2seq_flan_full |  | hf_seq2seq | 1 |  | 1 | 42 | 0.7591 ± – | 0.7653 ± – | 0.7184 ± – |
| hf_seq2seq_flan_full | seed=43 | hf_seq2seq | 1 |  | 1 | 43 | 0.7494 ± – | 0.8159 ± – | 0.7365 ± – |
| hf_seq2seq_flan_full | seed=44 | hf_seq2seq | 1 |  | 1 | 44 | 0.7321 ± – | 0.8159 ± – | 0.7256 ± – |
| hf_seq2seq_flan |  | hf_seq2seq | 1 |  | 1 | 42 | 0.7303 ± – | 0.8159 ± – | 0.7148 ± – |
| mdeberta_multi_xlmr |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.6942 ± – | 0.8267 ± – | 0.7148 ± – |
| ens_gbdt_tfidf_sym |  | ensemble |  | ? | 1 | ? | 0.6063 ± – | 0.9531 ± – | 0.6895 ± – |
| gbdt_surface |  | features_gbdt | 1 |  | 2 | 42 | 0.5956 ± 0.0000 | 0.8375 ± 0.0000 | 0.6101 ± 0.0000 |
| gbdt_surface | random_state=43 | features_gbdt | 1 |  | 1 | 43 | 0.5956 ± – | 0.8375 ± – | 0.6101 ± – |
| ens_gbdt_tfidf_plain |  | ensemble |  | ? | 1 | ? | 0.5943 ± – | 0.8556 ± – | 0.6426 ± – |
| gbdt_surface | random_state=44 | features_gbdt | 1 |  | 1 | 44 | 0.5897 ± – | 0.8195 ± – | 0.6029 ± – |
| gbdt_surface |  | features_gbdt | 1 | ✓ | 1 | 42 | 0.5850 ± – | 0.9134 ± – | 0.6390 ± – |
| hf_seq2seq_mt5_v2 |  | hf_seq2seq | 1 |  | 1 | 42 | 0.5442 ± – | 0.5776 ± – | 0.5162 ± – |
| baseline_tfidf_lr |  | tfidf_lr | 1,2 | ✓ | 1 | 42 | 0.5431 ± – | 0.9314 ± – | 0.6101 ± – |
| baseline_tfidf_lr |  | tfidf_lr | 1 | ✓ | 3 | 42 | 0.5347 ± 0.0000 | 0.9242 ± 0.0000 | 0.6101 ± 0.0000 |
| baseline_tfidf_lr |  | tfidf_lr | 1 |  | 3 | 42 | 0.5222 ± 0.0000 | 0.8231 ± 0.0000 | 0.5415 ± 0.0000 |
| llm_prompt_few | seed=43 | llm_prompt | 1,2,3,4 |  | 1 | 43 | 0.2894 ± – | 0.5523 ± – | 0.2419 ± – |
| llm_prompt_few |  | llm_prompt | 1,2,3,4 |  | 1 | 42 | 0.2413 ± – | 0.5199 ± – | 0.2166 ± – |
| llm_prompt_few | seed=44 | llm_prompt | 1,2,3,4 |  | 1 | 44 | 0.2145 ± – | 0.7076 ± – | 0.2419 ± – |
| llm_prompt_zero |  | llm_prompt | 1,2,3,4 |  | 1 | 42 | 0.1994 ± – | 0.5812 ± – | 0.1625 ± – |
| llm_prompt_zero | seed=43 | llm_prompt | 1,2,3,4 |  | 1 | 43 | 0.1994 ± – | 0.5812 ± – | 0.1625 ± – |
| llm_prompt_zero | seed=44 | llm_prompt | 1,2,3,4 |  | 1 | 44 | 0.1994 ± – | 0.5812 ± – | 0.1625 ± – |
| majority |  | majority | 1 |  | 3 | 42,43,44 | 0.1287 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hf_seq2seq_mt5 |  | hf_seq2seq | 1,2,3,4 |  | 1 | 42 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
| hf_seq2seq_mt5 | early_stopping_patience=1, seed=43 | hf_seq2seq | 1,2,3,4 |  | 1 | 43 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
| hf_seq2seq_mt5 | early_stopping_patience=1, seed=44 | hf_seq2seq | 1,2,3,4 |  | 1 | 44 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |

## track2

| config | 差異 | 模型 | train tracks | 對稱推論 | n | seeds | wF1 | SoftCons | HardCons |
|---|---|---|---|---|---:|---|---:|---:|---:|
| ens_e1_translate_en |  | ensemble |  | ? | 1 | ? | 0.8186 ± – | 0.8845 ± – | 0.8339 ± – |
| llm_lora |  | hf_llm_lora | 1,2,3,4 |  | 1 | 42 | 0.8061 ± – | 0.8736 ± – | 0.8231 ± – |
| ens_final_e1 |  | ensemble |  |  | 1 | ? | 0.7977 ± – | 0.8845 ± – | 0.8123 ± – |
| lang3_plain |  | ensemble |  | ? | 1 | ? | 0.7959 ± – | 0.8845 ± – | 0.8195 ± – |
| ens_mdeberta_multi_lang_3seed |  | ensemble |  | ? | 1 | ? | 0.7945 ± – | 0.8809 ± – | 0.8159 ± – |
| ens_final_e2 |  | ensemble |  |  | 1 | ? | 0.7929 ± – | 0.8664 ± – | 0.8051 ± – |
| mdeberta_nli |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7914 ± – | 0.8736 ± – | 0.8123 ± – |
| lang3_sym |  | ensemble |  | ? | 1 | ? | 0.7905 ± – | 0.9134 ± – | 0.8267 ± – |
| ens_mdeberta_multi_lang_3seed_cons01 |  | ensemble |  | ? | 1 | ? | 0.7900 ± – | 0.8881 ± – | 0.8159 ± – |
| mdeberta_multi_lang |  | hf_cross_encoder | 1,2,3,4 |  | 3 | 42,43,44 | 0.7896 ± 0.0057 | 0.8760 ± 0.0182 | 0.8075 ± 0.0163 |
| mdeberta_cons01 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7864 ± – | 0.9134 ± – | 0.8303 ± – |
| mdeberta_flip |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7852 ± – | 0.8700 ± – | 0.7834 ± – |
| mdeberta_cons01 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7851 ± – | 0.8845 ± – | 0.8051 ± – |
| mdeberta |  | hf_cross_encoder | 1,2,3,4 |  | 6 | 42,43,44 | 0.7846 ± 0.0132 | 0.8706 ± 0.0159 | 0.8014 ± 0.0207 |
| hf_cross_encoder_wang_ensemble |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7839 ± – | 0.8773 ± – | 0.8051 ± – |
| mdeberta_consistency |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 44 | 0.7817 ± – | 0.9097 ± – | 0.8195 ± – |
| mdeberta_cons01 | lr=3e-05 | hf_cross_encoder | 1,2,3,4 | ✓ | 2 | 42,43 | 0.7811 ± 0.0019 | 0.8737 ± 0.0052 | 0.8014 ± 0.0052 |
| translate_en |  | hf_translate_en | 1,2,3,4 |  | 3 | 42,43,44 | 0.7801 ± 0.0008 | 0.8436 ± 0.0021 | 0.7786 ± 0.0091 |
| translate_en | translation_cache=/content/dai_recovery/translation_cache_nllb1.3B.json | hf_translate_en | 1,2,3,4 |  | 3 | 42,43,44 | 0.7801 ± 0.0008 | 0.8436 ± 0.0021 | 0.7786 ± 0.0091 |
| mdeberta_cons05 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7800 ± – | 0.8736 ± – | 0.7942 ± – |
| mdeberta | epochs=3 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7788 ± – | 0.8267 ± – | 0.7690 ± – |
| ens_mdeberta_flan_multi |  | ensemble |  | ? | 1 | ? | 0.7744 ± – | 0.8845 ± – | 0.8123 ± – |
| mdeberta_flip |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7735 ± – | 0.8339 ± – | 0.7581 ± – |
| mdeberta_multi_lang | lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7731 ± – | 0.8845 ± – | 0.7978 ± – |
| neg_ens_plain |  | neg_threshold |  |  | 1 | ? | 0.7725 ± – | 0.9278 ± – | 0.8484 ± – |
| mdeberta_cons05 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7720 ± – | 0.8375 ± – | 0.7690 ± – |
| mdeberta | lr=1e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7702 ± – | 0.8700 ± – | 0.7834 ± – |
| mdeberta | epochs=3, lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7685 ± – | 0.8303 ± – | 0.7653 ± – |
| mdeberta_cons10 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7678 ± – | 0.8773 ± – | 0.7942 ± – |
| mdeberta_cons10 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7625 ± – | 0.8448 ± – | 0.7690 ± – |
| mdeberta | epochs=3, lr=1e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7611 ± – | 0.8700 ± – | 0.7762 ± – |
| neg_ens_sym |  | neg_threshold |  | ✓ | 1 | ? | 0.7609 ± – | 0.9711 ± – | 0.8592 ± – |
| mdeberta | lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 2 | 42 | 0.7581 ± 0.0186 | 0.8592 ± 0.0255 | 0.7743 ± 0.0332 |
| mdeberta | lr=2e-05 | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7482 ± – | 0.8881 ± – | 0.7762 ± – |
| mdeberta_mono_t2 |  | hf_cross_encoder | 2 |  | 1 | 42 | 0.7424 ± – | 0.8231 ± – | 0.7365 ± – |
| xlmr_large |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7325 ± – | 0.8231 ± – | 0.7292 ± – |
| hf_seq2seq_flan_multi |  | hf_seq2seq | 1,2,3,4 |  | 1 | 42 | 0.7073 ± – | 0.8556 ± – | 0.7437 ± – |
| mdeberta_multi_xlmr |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.6689 ± – | 0.7906 ± – | 0.6570 ± – |
| ens_gbdt_tfidf_sym |  | ensemble |  | ? | 1 | ? | 0.5695 ± – | 0.9495 ± – | 0.6715 ± – |
| ens_gbdt_tfidf_plain |  | ensemble |  | ? | 1 | ? | 0.5669 ± – | 0.8520 ± – | 0.6354 ± – |
| gbdt_surface_t2 |  | features_gbdt | 2 | ✓ | 1 | 42 | 0.5602 ± – | 0.9422 ± – | 0.6318 ± – |
| gbdt_surface_t2 |  | features_gbdt | 2 |  | 2 | 42 | 0.5472 ± 0.0000 | 0.8556 ± 0.0000 | 0.5884 ± 0.0000 |
| gbdt_surface_t2 | random_state=43 | features_gbdt | 2 |  | 1 | 43 | 0.5472 ± – | 0.8556 ± – | 0.5884 ± – |
| gbdt_surface_t2 | random_state=44 | features_gbdt | 2 |  | 1 | 44 | 0.5472 ± – | 0.8556 ± – | 0.5884 ± – |
| baseline_tfidf_lr |  | tfidf_lr | 1,2 | ✓ | 1 | 42 | 0.5461 ± – | 0.9242 ± – | 0.6245 ± – |
| baseline_tfidf_lr |  | tfidf_lr | 2 | ✓ | 2 | 42 | 0.5356 ± 0.0000 | 0.9278 ± 0.0000 | 0.6245 ± 0.0000 |
| baseline_tfidf_lr |  | tfidf_lr | 2 |  | 2 | 42 | 0.5190 ± 0.0000 | 0.7798 ± 0.0000 | 0.5487 ± 0.0000 |
| llm_prompt_few | seed=43 | llm_prompt | 1,2,3,4 |  | 1 | 43 | 0.2891 ± – | 0.4007 ± – | 0.2058 ± – |
| llm_prompt_few |  | llm_prompt | 1,2,3,4 |  | 1 | 42 | 0.2508 ± – | 0.5993 ± – | 0.2527 ± – |
| llm_prompt_few | seed=44 | llm_prompt | 1,2,3,4 |  | 1 | 44 | 0.2446 ± – | 0.6390 ± – | 0.2671 ± – |
| llm_prompt_zero |  | llm_prompt | 1,2,3,4 |  | 1 | 42 | 0.2309 ± – | 0.4260 ± – | 0.1408 ± – |
| llm_prompt_zero | seed=43 | llm_prompt | 1,2,3,4 |  | 1 | 43 | 0.2309 ± – | 0.4260 ± – | 0.1408 ± – |
| llm_prompt_zero | seed=44 | llm_prompt | 1,2,3,4 |  | 1 | 44 | 0.2309 ± – | 0.4260 ± – | 0.1408 ± – |
| majority_t2 |  | majority | 2 |  | 3 | 42,43,44 | 0.1287 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hf_seq2seq_mt5 |  | hf_seq2seq | 1,2,3,4 |  | 1 | 42 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
| hf_seq2seq_mt5 | early_stopping_patience=1, seed=43 | hf_seq2seq | 1,2,3,4 |  | 1 | 43 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
| hf_seq2seq_mt5 | early_stopping_patience=1, seed=44 | hf_seq2seq | 1,2,3,4 |  | 1 | 44 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |

## track3

| config | 差異 | 模型 | train tracks | 對稱推論 | n | seeds | wF1 | SoftCons | HardCons |
|---|---|---|---|---|---:|---|---:|---:|---:|
| ens_e1_translate_en |  | ensemble |  | ? | 1 | ? | 0.7874 ± – | 0.8520 ± – | 0.7942 ± – |
| ens_final_e2 |  | ensemble |  |  | 1 | ? | 0.7810 ± – | 0.8592 ± – | 0.7870 ± – |
| ens_mdeberta_multi_lang_3seed |  | ensemble |  | ? | 1 | ? | 0.7798 ± – | 0.8700 ± – | 0.7906 ± – |
| lang3_plain |  | ensemble |  | ? | 1 | ? | 0.7798 ± – | 0.8700 ± – | 0.7906 ± – |
| lang3_sym |  | ensemble |  | ? | 1 | ? | 0.7788 ± – | 0.8953 ± – | 0.8123 ± – |
| ens_final_e1 |  | ensemble |  |  | 1 | ? | 0.7785 ± – | 0.8556 ± – | 0.7870 ± – |
| mdeberta_consistency |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 44 | 0.7751 ± – | 0.8917 ± – | 0.8087 ± – |
| mdeberta_nli |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7749 ± – | 0.8592 ± – | 0.7906 ± – |
| mdeberta_cons10 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7745 ± – | 0.8448 ± – | 0.7834 ± – |
| mdeberta_cons10 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7735 ± – | 0.8700 ± – | 0.7978 ± – |
| mdeberta_multi_lang |  | hf_cross_encoder | 1,2,3,4 |  | 3 | 42,43,44 | 0.7687 ± 0.0096 | 0.8568 ± 0.0104 | 0.7810 ± 0.0205 |
| mdeberta_multi_lang | lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7666 ± – | 0.8592 ± – | 0.7762 ± – |
| mdeberta |  | hf_cross_encoder | 1,2,3,4 |  | 6 | 42,43,44 | 0.7660 ± 0.0150 | 0.8399 ± 0.0175 | 0.7690 ± 0.0207 |
| ens_mdeberta_multi_lang_3seed_cons01 |  | ensemble |  | ? | 1 | ? | 0.7625 ± – | 0.8664 ± – | 0.7834 ± – |
| ens_mdeberta_flan_multi |  | ensemble |  | ? | 1 | ? | 0.7606 ± – | 0.8556 ± – | 0.7726 ± – |
| mdeberta_flip |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7596 ± – | 0.8087 ± – | 0.7545 ± – |
| mdeberta | epochs=3 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7595 ± – | 0.8267 ± – | 0.7401 ± – |
| mdeberta_cons05 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7580 ± – | 0.8700 ± – | 0.7762 ± – |
| mdeberta_cons05 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7567 ± – | 0.8267 ± – | 0.7509 ± – |
| hf_cross_encoder_wang_ensemble |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7557 ± – | 0.8700 ± – | 0.7762 ± – |
| mdeberta | lr=1e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7550 ± – | 0.8448 ± – | 0.7617 ± – |
| mdeberta_flip |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7550 ± – | 0.8303 ± – | 0.7581 ± – |
| mdeberta | lr=2e-05 | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7549 ± – | 0.8953 ± – | 0.7870 ± – |
| mdeberta_cons01 | lr=3e-05 | hf_cross_encoder | 1,2,3,4 | ✓ | 2 | 42,43 | 0.7549 ± 0.0006 | 0.8719 ± 0.0077 | 0.7798 ± 0.0051 |
| neg_ens_plain |  | neg_threshold |  |  | 1 | ? | 0.7541 ± – | 0.9242 ± – | 0.8339 ± – |
| neg_ens_sym |  | neg_threshold |  | ✓ | 1 | ? | 0.7512 ± – | 0.9531 ± – | 0.8556 ± – |
| mdeberta_mono_t3 |  | hf_cross_encoder | 3 |  | 1 | 42 | 0.7506 ± – | 0.8448 ± – | 0.7798 ± – |
| mdeberta | lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 2 | 42 | 0.7493 ± 0.0066 | 0.8520 ± 0.0102 | 0.7599 ± 0.0076 |
| translate_en |  | hf_translate_en | 1,2,3,4 |  | 3 | 42,43,44 | 0.7492 ± 0.0044 | 0.8387 ± 0.0127 | 0.7557 ± 0.0055 |
| translate_en | translation_cache=/content/dai_recovery/translation_cache_nllb1.3B.json | hf_translate_en | 1,2,3,4 |  | 3 | 42,43,44 | 0.7492 ± 0.0044 | 0.8387 ± 0.0127 | 0.7557 ± 0.0055 |
| mdeberta | epochs=3, lr=1e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7481 ± – | 0.8303 ± – | 0.7581 ± – |
| mdeberta_cons01 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7408 ± – | 0.8195 ± – | 0.7473 ± – |
| mdeberta | epochs=3, lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7379 ± – | 0.7906 ± – | 0.7148 ± – |
| mdeberta_cons01 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7341 ± – | 0.8773 ± – | 0.7726 ± – |
| llm_lora |  | hf_llm_lora | 1,2,3,4 |  | 1 | 42 | 0.7268 ± – | 0.7978 ± – | 0.7112 ± – |
| xlmr_large |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7223 ± – | 0.8014 ± – | 0.7148 ± – |
| mdeberta_multi_xlmr |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.6531 ± – | 0.8123 ± – | 0.6787 ± – |
| hf_seq2seq_flan_multi |  | hf_seq2seq | 1,2,3,4 |  | 1 | 42 | 0.6285 ± – | 0.7184 ± – | 0.6065 ± – |
| ens_gbdt_tfidf_sym |  | ensemble |  | ? | 1 | ? | 0.5679 ± – | 0.9531 ± – | 0.6787 ± – |
| ens_gbdt_tfidf_plain |  | ensemble |  | ? | 1 | ? | 0.5635 ± – | 0.8375 ± – | 0.6173 ± – |
| baseline_tfidf_lr |  | tfidf_lr | 3 | ✓ | 2 | 42 | 0.5457 ± 0.0000 | 0.9061 ± 0.0000 | 0.6390 ± 0.0000 |
| baseline_tfidf_lr |  | tfidf_lr | 3 |  | 2 | 42 | 0.5341 ± 0.0000 | 0.7870 ± 0.0000 | 0.5632 ± 0.0000 |
| gbdt_surface_t3 |  | features_gbdt | 3 | ✓ | 1 | 42 | 0.5121 ± – | 0.9097 ± – | 0.6065 ± – |
| gbdt_surface_t3 |  | features_gbdt | 3 |  | 2 | 42 | 0.4996 ± 0.0000 | 0.8520 ± 0.0000 | 0.5632 ± 0.0000 |
| gbdt_surface_t3 | random_state=43 | features_gbdt | 3 |  | 1 | 43 | 0.4996 ± – | 0.8520 ± – | 0.5632 ± – |
| gbdt_surface_t3 | random_state=44 | features_gbdt | 3 |  | 1 | 44 | 0.4996 ± – | 0.8520 ± – | 0.5632 ± – |
| llm_prompt_few |  | llm_prompt | 1,2,3,4 |  | 1 | 42 | 0.2447 ± – | 0.4188 ± – | 0.1516 ± – |
| llm_prompt_few | seed=44 | llm_prompt | 1,2,3,4 |  | 1 | 44 | 0.2210 ± – | 0.3105 ± – | 0.1047 ± – |
| llm_prompt_few | seed=43 | llm_prompt | 1,2,3,4 |  | 1 | 43 | 0.2179 ± – | 0.1047 ± – | 0.0397 ± – |
| llm_prompt_zero |  | llm_prompt | 1,2,3,4 |  | 1 | 42 | 0.1981 ± – | 0.2563 ± – | 0.0686 ± – |
| llm_prompt_zero | seed=43 | llm_prompt | 1,2,3,4 |  | 1 | 43 | 0.1981 ± – | 0.2563 ± – | 0.0686 ± – |
| llm_prompt_zero | seed=44 | llm_prompt | 1,2,3,4 |  | 1 | 44 | 0.1981 ± – | 0.2563 ± – | 0.0686 ± – |
| majority_t3 |  | majority | 3 |  | 3 | 42,43,44 | 0.1287 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hf_seq2seq_mt5 |  | hf_seq2seq | 1,2,3,4 |  | 1 | 42 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
| hf_seq2seq_mt5 | early_stopping_patience=1, seed=43 | hf_seq2seq | 1,2,3,4 |  | 1 | 43 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
| hf_seq2seq_mt5 | early_stopping_patience=1, seed=44 | hf_seq2seq | 1,2,3,4 |  | 1 | 44 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |

## track4

| config | 差異 | 模型 | train tracks | 對稱推論 | n | seeds | wF1 | SoftCons | HardCons |
|---|---|---|---|---|---:|---|---:|---:|---:|
| ens_e1_translate_en |  | ensemble |  | ? | 1 | ? | 0.7890 ± – | 0.8646 ± – | 0.7996 ± – |
| translate_en |  | hf_translate_en | 1,2,3,4 |  | 3 | 42,43,44 | 0.7780 ± 0.0066 | 0.8470 ± 0.0137 | 0.7792 ± 0.0072 |
| translate_en | translation_cache=/content/dai_recovery/translation_cache_nllb1.3B.json | hf_translate_en | 1,2,3,4 |  | 3 | 42,43,44 | 0.7780 ± 0.0066 | 0.8470 ± 0.0137 | 0.7792 ± 0.0072 |
| ens_final_e2 |  | ensemble |  |  | 1 | ? | 0.7676 ± – | 0.8556 ± – | 0.7810 ± – |
| ens_final_e1 |  | ensemble |  |  | 1 | ? | 0.7660 ± – | 0.8532 ± – | 0.7768 ± – |
| lang3_plain |  | ensemble |  | ? | 1 | ? | 0.7659 ± – | 0.8580 ± – | 0.7798 ± – |
| lang3_sym |  | ensemble |  | ? | 1 | ? | 0.7656 ± – | 0.8875 ± – | 0.7990 ± – |
| ens_mdeberta_multi_lang_3seed |  | ensemble |  | ? | 1 | ? | 0.7655 ± – | 0.8580 ± – | 0.7792 ± – |
| mdeberta_multi_lang | lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7650 ± – | 0.8562 ± – | 0.7738 ± – |
| mdeberta_consistency |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 44 | 0.7627 ± – | 0.8923 ± – | 0.7984 ± – |
| ens_mdeberta_multi_lang_3seed_cons01 |  | ensemble |  | ? | 1 | ? | 0.7587 ± – | 0.8658 ± – | 0.7792 ± – |
| mdeberta_nli |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7579 ± – | 0.8339 ± – | 0.7581 ± – |
| mdeberta_multi_lang |  | hf_cross_encoder | 1,2,3,4 |  | 3 | 42,43,44 | 0.7549 ± 0.0059 | 0.8466 ± 0.0120 | 0.7659 ± 0.0178 |
| mdeberta |  | hf_cross_encoder | 1,2,3,4 |  | 6 | 42,43,44 | 0.7519 ± 0.0035 | 0.8401 ± 0.0077 | 0.7574 ± 0.0056 |
| neg_ens_plain |  | neg_threshold |  |  | 1 | ? | 0.7507 ± – | 0.9266 ± – | 0.8303 ± – |
| hf_cross_encoder_wang_ensemble |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7497 ± – | 0.8676 ± – | 0.7768 ± – |
| mdeberta_cons01 | lr=3e-05 | hf_cross_encoder | 1,2,3,4 | ✓ | 2 | 42,43 | 0.7482 ± 0.0117 | 0.8679 ± 0.0072 | 0.7726 ± 0.0120 |
| ens_mdeberta_flan_multi |  | ensemble |  | ? | 1 | ? | 0.7480 ± – | 0.8688 ± – | 0.7768 ± – |
| neg_ens_sym |  | neg_threshold |  | ✓ | 1 | ? | 0.7470 ± – | 0.9693 ± – | 0.8556 ± – |
| mdeberta_cons01 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7462 ± – | 0.8508 ± – | 0.7563 ± – |
| mdeberta_cons01 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7451 ± – | 0.8923 ± – | 0.7822 ± – |
| mdeberta_flip |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7433 ± – | 0.8261 ± – | 0.7383 ± – |
| mdeberta | lr=1e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7432 ± – | 0.8436 ± – | 0.7533 ± – |
| mdeberta | lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 2 | 42 | 0.7422 ± 0.0045 | 0.8399 ± 0.0136 | 0.7479 ± 0.0119 |
| mdeberta | lr=2e-05 | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7412 ± – | 0.8791 ± – | 0.7696 ± – |
| mdeberta_flip |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7406 ± – | 0.7840 ± – | 0.7094 ± – |
| mdeberta | epochs=3 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7398 ± – | 0.7858 ± – | 0.7052 ± – |
| mdeberta | epochs=3, lr=2e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7387 ± – | 0.8135 ± – | 0.7262 ± – |
| mdeberta_cons10 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7355 ± – | 0.8039 ± – | 0.7268 ± – |
| mdeberta_cons10 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7345 ± – | 0.8351 ± – | 0.7455 ± – |
| mdeberta_cons05 |  | hf_cross_encoder | 1,2,3,4 | ✓ | 1 | 42 | 0.7335 ± – | 0.8478 ± – | 0.7455 ± – |
| mdeberta_cons05 |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7302 ± – | 0.7966 ± – | 0.7148 ± – |
| mdeberta | epochs=3, lr=1e-05 | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.7238 ± – | 0.8345 ± – | 0.7359 ± – |
| llm_lora |  | hf_llm_lora | 1,2,3,4 |  | 1 | 42 | 0.7198 ± – | 0.7419 ± – | 0.6817 ± – |
| xlmr_large |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.6997 ± – | 0.7852 ± – | 0.6871 ± – |
| hf_seq2seq_flan_multi |  | hf_seq2seq | 1,2,3,4 |  | 1 | 42 | 0.6339 ± – | 0.7521 ± – | 0.6203 ± – |
| mdeberta_multi_xlmr |  | hf_cross_encoder | 1,2,3,4 |  | 1 | 42 | 0.6318 ± – | 0.7822 ± – | 0.6384 ± – |
| ens_gbdt_tfidf_sym |  | ensemble |  | ? | 1 | ? | 0.5417 ± – | 0.9513 ± – | 0.6474 ± – |
| ens_gbdt_tfidf_plain |  | ensemble |  | ? | 1 | ? | 0.5396 ± – | 0.8339 ± – | 0.5860 ± – |
| baseline_tfidf_lr |  | tfidf_lr | 4 | ✓ | 2 | 42 | 0.5350 ± 0.0000 | 0.9140 ± 0.0000 | 0.6101 ± 0.0000 |
| baseline_tfidf_lr |  | tfidf_lr | 4 |  | 2 | 42 | 0.5297 ± 0.0000 | 0.7924 ± 0.0000 | 0.5463 ± 0.0000 |
| gbdt_surface_t4 | random_state=44 | features_gbdt | 4 |  | 1 | 44 | 0.4303 ± – | 0.9097 ± – | 0.5566 ± – |
| gbdt_surface_t4 |  | features_gbdt | 4 | ✓ | 1 | 42 | 0.4301 ± – | 0.9771 ± – | 0.5818 ± – |
| gbdt_surface_t4 |  | features_gbdt | 4 |  | 2 | 42 | 0.4259 ± 0.0000 | 0.9164 ± 0.0000 | 0.5560 ± 0.0000 |
| gbdt_surface_t4 | random_state=43 | features_gbdt | 4 |  | 1 | 43 | 0.4259 ± – | 0.9164 ± – | 0.5560 ± – |
| llm_prompt_few | seed=43 | llm_prompt | 1,2,3,4 |  | 1 | 43 | 0.2606 ± – | 0.3105 ± – | 0.1408 ± – |
| llm_prompt_few |  | llm_prompt | 1,2,3,4 |  | 1 | 42 | 0.2567 ± – | 0.5361 ± – | 0.2082 ± – |
| llm_prompt_few | seed=44 | llm_prompt | 1,2,3,4 |  | 1 | 44 | 0.2163 ± – | 0.5337 ± – | 0.1895 ± – |
| llm_prompt_zero |  | llm_prompt | 1,2,3,4 |  | 1 | 42 | 0.2060 ± – | 0.2100 ± – | 0.0698 ± – |
| llm_prompt_zero | seed=43 | llm_prompt | 1,2,3,4 |  | 1 | 43 | 0.2060 ± – | 0.2100 ± – | 0.0698 ± – |
| llm_prompt_zero | seed=44 | llm_prompt | 1,2,3,4 |  | 1 | 44 | 0.2060 ± – | 0.2100 ± – | 0.0698 ± – |
| majority_t4 |  | majority | 4 |  | 3 | 42,43,44 | 0.1287 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hf_seq2seq_mt5 |  | hf_seq2seq | 1,2,3,4 |  | 1 | 42 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
| hf_seq2seq_mt5 | early_stopping_patience=1, seed=43 | hf_seq2seq | 1,2,3,4 |  | 1 | 43 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
| hf_seq2seq_mt5 | early_stopping_patience=1, seed=44 | hf_seq2seq | 1,2,3,4 |  | 1 | 44 | 0.1287 ± – | 0.0000 ± – | 0.0000 ± – |
