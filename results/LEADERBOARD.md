# Dev Leaderboard（自動產生，勿手動修改）

產生方式：`python scripts/leaderboard.py`

## track1

| HardCons | SoftCons | wF1 | 模型 | config | 成員 | 對稱推論 | 備註 | run_id |
|---:|---:|---:|---|---|---|---|---|---|
| 0.8845 | 0.9495 | 0.7937 | neg_threshold | neg_ens_sym | 林綖宣 | ✓ | 20261225-060019_lang3_sym_f74d + 20261225-061758_neg_mdeberta_multi_lang.json | `20261225-063206_neg_ens_sym_f096` |
| 0.8700 | 0.9206 | 0.8106 | neg_threshold | neg_ens_plain | 林綖宣 |  | 20261225-055849_lang3_plain_853b + 20261225-061758_neg_mdeberta_multi_lang.json | `20261225-063203_neg_ens_plain_86a2` |
| 0.8592 | 0.8917 | 0.8389 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-072500_translate_en_7135` |
| 0.8592 | 0.8917 | 0.8389 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 43 | `20261225-085040_translate_en_c3a8` |
| 0.8556 | 0.9025 | 0.8265 | ensemble | ens_mdeberta_flan_multi | 王緯宸 |  | 20261212-214946_hf_cross_encoder_wang_ensemble_8bc1 + 20261212-213330_hf_seq2seq_flan_multi_1129 | `20261212-220744_ens_mdeberta_flan_multi_d1b1` |
| 0.8556 | 0.8953 | 0.8288 | ensemble | ens_final_e1 | 王緯宸 |  | Plain, equal per-model weights. 20261221-225822_mdeberta_7356 + 20261213-170539_mdeberta_0641 + 20261221-230602_mdeberta_bff6 + 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261221-231358_ens_final_e1_f265` |
| 0.8556 | 0.8953 | 0.8307 | ensemble | ens_final_e2 | 王緯宸 |  | Plain, equal per-model weights. 20261221-225822_mdeberta_7356 + 20261213-170539_mdeberta_0641 + 20261221-230602_mdeberta_bff6 + 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e + 20261214-141121_mdeberta_cons01_020d + 20261215-135412_mdeberta_cons01_03ad + 20261215-135150_mdeberta_consistency_a5e9 | `20261221-231402_ens_final_e2_3e91` |
| 0.8556 | 0.8917 | 0.8350 | ensemble | ens_e1_translate_en | 蔡翔宇 |  | E1 的 6 個模型 + translate_en seed 42/43/44。mdeberta 20261221-225822_7356, 20261213-170539_0641, 20261221-230602_bff6; 語言標記三 seed 用 20261225-055849_lang3_plain_853b（權重 3）; translate_en 20261225-071159_91a5, 072500_7135, 073438_9e1f | `20261225-110307_ens_e1_translate_en_c8d9` |
| 0.8520 | 0.8953 | 0.8247 | hf_cross_encoder | hf_cross_encoder_wang_ensemble | 王緯宸 |  | Independent local run for ensemble; base settings from 20261209-020747_mdeberta_b71b; FP32, batch16 grad_accum2, eval batch32; snapshot a0484667b22365f84929a935b5e50a51f71f159d | `20261212-214946_hf_cross_encoder_wang_ensemble_8bc1` |
| 0.8484 | 0.8989 | 0.8188 | ensemble | lang3_sym | 林綖宣 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261225-060019_lang3_sym_f74d` |
| 0.8484 | 0.8881 | 0.8352 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-071159_translate_en_91a5` |
| 0.8484 | 0.8881 | 0.8352 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 42 | `20261225-083849_translate_en_5784` |
| 0.8448 | 0.8953 | 0.8116 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 lr3e-5 sym on RTX4060 eval_bs1 | `20261214-141121_mdeberta_cons01_020d` |
| 0.8448 | 0.8917 | 0.8204 | ensemble | ens_mdeberta_multi_lang_3seed_cons01 | 王緯宸 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e + 20261214-141121_mdeberta_cons01_020d | `20261214-232647_ens_mdeberta_multi_lang_3seed_cons01_0e25` |
| 0.8448 | 0.8917 | 0.8154 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-073438_translate_en_9e1f` |
| 0.8448 | 0.8917 | 0.8154 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 44 | `20261225-085929_translate_en_3001` |
| 0.8412 | 0.9061 | 0.8023 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 on | `20261212-104033_mdeberta_cons01_d86f` |
| 0.8375 | 0.8953 | 0.8053 | hf_cross_encoder | mdeberta | 林綖宣 | ✓ | lin: sym on | `20261212-091002_mdeberta_535f` |
| 0.8375 | 0.8773 | 0.8246 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | CP2 seed 42; Colab T4; snapshot 5893374 with float32 model initialization | `20261213-113158_mdeberta_multi_lang_4d8f` |
| 0.8375 | 0.8700 | 0.8165 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=44 | `20261214-022222_mdeberta_multi_lang_892e` |
| 0.8375 | 0.8845 | 0.8150 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 lr3e-5 sym on seed43 eval_bs1 | `20261215-135412_mdeberta_cons01_03ad` |
| 0.8339 | 0.8736 | 0.8161 | hf_cross_encoder | mdeberta_cons05 | 林綖宣 | ✓ | lin: cons05 on RTX4060 eval_bs1 | `20261213-095126_mdeberta_cons05_c989` |
| 0.8339 | 0.9097 | 0.8040 | hf_cross_encoder | mdeberta_consistency | 林綖宣 | ✓ | cons_lambda=0.1 lr=3e-5 sym=true ebs=1 seed=44 | `20261215-135150_mdeberta_consistency_a5e9` |
| 0.8339 | 0.8881 | 0.8137 | hf_cross_encoder | mdeberta | 王緯宸 |  | Final ensemble input: plain seed 44 local retrain; original checkpoint not accessible | `20261221-230602_mdeberta_bff6` |
| 0.8303 | 0.8736 | 0.8174 | ensemble | ens_mdeberta_multi_lang_3seed | 王緯宸 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261214-232643_ens_mdeberta_multi_lang_3seed_553e` |
| 0.8303 | 0.8736 | 0.8174 | ensemble | lang3_plain | 林綖宣 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261225-055849_lang3_plain_853b` |
| 0.8267 | 0.8700 | 0.8124 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=3e-5 ep=5 | `20261213-025546_mdeberta_456c` |
| 0.8267 | 0.8700 | 0.8124 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=42 | `20261213-165356_mdeberta_0c27` |
| 0.8267 | 0.8881 | 0.8074 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=44 | `20261213-171645_mdeberta_6eab` |
| 0.8231 | 0.8664 | 0.8106 | hf_cross_encoder | mdeberta | 林綖宣 |  | lin: sym off | `20261212-083221_mdeberta_1201` |
| 0.8231 | 0.8809 | 0.8041 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 |  | lin: cons01 off | `20261212-094507_mdeberta_cons01_c950` |
| 0.8231 | 0.8700 | 0.8095 | hf_cross_encoder | mdeberta | 王緯宸 |  | Final ensemble input: plain seed 42 local retrain; original checkpoint not accessible | `20261221-225822_mdeberta_7356` |
| 0.8231 | 0.8700 | 0.8104 | hf_cross_encoder | mdeberta_nli | 蔡翔宇 |  | NLI init seed 42, RTX 4060 | `20261225-034645_mdeberta_nli_174b` |
| 0.8195 | 0.8664 | 0.8035 | hf_cross_encoder | mdeberta | 許逸銘 |  | baseline T1-4 | `20261209-020747_mdeberta_b71b` |
| 0.8195 | 0.8628 | 0.8178 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=1e-5 ep=5 | `20261213-023247_mdeberta_98d8` |
| 0.8159 | 0.8592 | 0.8094 | hf_cross_encoder | mdeberta_t1 | 許逸銘 |  | baseline T1 only | `20261208-202552_mdeberta_t1_0e62` |
| 0.8159 | 0.8628 | 0.7925 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=1e-5 ep=3 | `20261213-022403_mdeberta_eb59` |
| 0.8159 | 0.8592 | 0.8145 | hf_cross_encoder | mdeberta_flip | 林綖宣 | ✓ | lin: flip sym on RTX4060 eval_bs1 | `20261214-111015_mdeberta_flip_3f56` |
| 0.8123 | 0.8520 | 0.8105 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=43 | `20261213-170539_mdeberta_0641` |
| 0.8123 | 0.8664 | 0.8028 | hf_cross_encoder | mdeberta_cons10 | 林綖宣 | ✓ | lin: cons10 on RTX4060 eval_bs1 | `20261214-004533_mdeberta_cons10_e5d8` |
| 0.8087 | 0.8484 | 0.8088 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=42 | `20261214-020010_mdeberta_multi_lang_3c7f` |
| 0.8087 | 0.8628 | 0.8114 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=43 | `20261214-021250_mdeberta_multi_lang_9c98` |
| 0.8051 | 0.8339 | 0.8096 | hf_cross_encoder | mdeberta_cons05 | 林綖宣 |  | lin: cons05 off RTX4060 eval_bs1 | `20261213-001502_mdeberta_cons05_094e` |
| 0.8014 | 0.8520 | 0.8038 | hf_cross_encoder | mdeberta_cons10 | 林綖宣 |  | lin: cons10 off RTX4060 eval_bs1 | `20261213-130336_mdeberta_cons10_691c` |
| 0.7978 | 0.8448 | 0.8099 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=3e-5 ep=3 | `20261213-024707_mdeberta_93c5` |
| 0.7942 | 0.8448 | 0.8001 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=2e-5 ep=3 | `20261213-020736_mdeberta_0f96` |
| 0.7906 | 0.8123 | 0.8170 | hf_llm_lora | llm_lora | 林綖宣 |  | LoRA 微調 LLM，A/B/C/D 四選一 | `20261225-070513_llm_lora_f332` |
| 0.7834 | 0.8484 | 0.7735 | hf_cross_encoder | xlmr_large | 許逸銘 |  | xlmr-large lr=1e-5 ep=5 bs=16 ga=2 seed=42 | `20261222-022500_xlmr_large_835f` |
| 0.7798 | 0.8195 | 0.8120 | hf_cross_encoder | mdeberta_flip | 林綖宣 |  | lin: flip sym off RTX4060 eval_bs1 | `20261214-084011_mdeberta_flip_24a2` |
| 0.7762 | 0.8339 | 0.7774 | hf_seq2seq | hf_seq2seq_flan_multi | 王緯宸 |  | Week 2 FLAN-T5 pooled train and dev tracks 1-4; saved model; seed42 | `20261212-213330_hf_seq2seq_flan_multi_1129` |
| 0.7365 | 0.8159 | 0.7494 | hf_seq2seq | hf_seq2seq_flan_full | 王緯宸 |  | Full three-epoch seq2seq; best dev epoch only; final seeds42/43/44; symmetric off | `20261208-212258_hf_seq2seq_flan_full_4cac` |
| 0.7256 | 0.8159 | 0.7321 | hf_seq2seq | hf_seq2seq_flan_full | 王緯宸 |  | Full three-epoch seq2seq; best dev epoch only; final seeds42/43/44; symmetric off | `20261208-212431_hf_seq2seq_flan_full_3e81` |
| 0.7184 | 0.7653 | 0.7591 | hf_seq2seq | hf_seq2seq_flan_full | 王緯宸 |  | Full three-epoch seq2seq; best dev epoch only; final seeds42/43/44; symmetric off | `20261208-212111_hf_seq2seq_flan_full_d91d` |
| 0.7148 | 0.8159 | 0.7303 | hf_seq2seq | hf_seq2seq_flan | 王緯宸 |  | Exploratory one-epoch seed42 FLAN-T5 T1 only; not final three-seed result | `20261208-210634_hf_seq2seq_flan_7780` |
| 0.7148 | 0.8267 | 0.6942 | hf_cross_encoder | mdeberta_multi_xlmr | 戴治心 |  | CP3 XLM-R architecture comparison, seed 42, Colab GPU, snapshot 5893374 with float32 model initialization | `20261215-082944_mdeberta_multi_xlmr_04f6` |
| 0.6895 | 0.9531 | 0.6063 | ensemble | ens_gbdt_tfidf_sym | 蔡翔宇 |  | 20261209-013902_gbdt_surface_6f27 + 20261209-013909_baseline_tfidf_lr_c4a2 | `20261209-014055_ens_gbdt_tfidf_sym_4f23` |
| 0.6426 | 0.8556 | 0.5943 | ensemble | ens_gbdt_tfidf_plain | 蔡翔宇 |  | 20261209-013839_gbdt_surface_67c5 + 20261209-014106_baseline_tfidf_lr_5959 | `20261209-014118_ens_gbdt_tfidf_plain_4e59` |
| 0.6390 | 0.9134 | 0.5850 | features_gbdt | gbdt_surface | 王緯宸 | ✓ | cai: gbdt T1 sym=true | `20261209-013902_gbdt_surface_6f27` |
| 0.6101 | 0.9242 | 0.5347 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | symmetric | `20261208-100036_baseline_tfidf_lr_932f` |
| 0.6101 | 0.9242 | 0.5347 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | per-track T1 sym=true | `20261208-101416_baseline_tfidf_lr_ba2d` |
| 0.6101 | 0.9314 | 0.5431 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | pipeline test | `20261208-104222_baseline_tfidf_lr_6278` |
| 0.6101 | 0.8375 | 0.5956 | features_gbdt | gbdt_surface | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205712_gbdt_surface_e6a6` |
| 0.6101 | 0.8375 | 0.5956 | features_gbdt | gbdt_surface | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205845_gbdt_surface_ee03` |
| 0.6101 | 0.8375 | 0.5956 | features_gbdt | gbdt_surface | 王緯宸 |  | cai: gbdt T1 sym=false | `20261209-013839_gbdt_surface_67c5` |
| 0.6101 | 0.9242 | 0.5347 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | cai: tfidf T1 sym | `20261209-013909_baseline_tfidf_lr_c4a2` |
| 0.6029 | 0.8195 | 0.5897 | features_gbdt | gbdt_surface | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-210020_gbdt_surface_c01b` |
| 0.5415 | 0.8231 | 0.5222 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | plain | `20261208-100123_baseline_tfidf_lr_b8bf` |
| 0.5415 | 0.8231 | 0.5222 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | per-track T1 sym=false | `20261208-101405_baseline_tfidf_lr_6faf` |
| 0.5415 | 0.8231 | 0.5222 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | cai: tfidf T1 plain | `20261209-014106_baseline_tfidf_lr_5959` |
| 0.5162 | 0.5776 | 0.5442 | hf_seq2seq | hf_seq2seq_mt5_v2 | 王緯宸 |  | Week 2 mT5 diagnosis: T1, lr=3e-4, five epochs, no early stopping | `20261212-212720_hf_seq2seq_mt5_v2_52cf` |
| 0.2419 | 0.5523 | 0.2894 | llm_prompt | llm_prompt_few | 王緯宸 |  | Complete few-shot comparison: one fixed train example per label; seed42/43/44; symmetric off | `20261208-211600_llm_prompt_few_048a` |
| 0.2419 | 0.7076 | 0.2145 | llm_prompt | llm_prompt_few | 王緯宸 |  | Complete few-shot comparison: one fixed train example per label; seed42/43/44; symmetric off | `20261208-211810_llm_prompt_few_16dc` |
| 0.2166 | 0.5199 | 0.2413 | llm_prompt | llm_prompt_few | 王緯宸 |  | Exploratory seed42 few-shot: one fixed train example per class; symmetric off | `20261208-210419_llm_prompt_few_ba97` |
| 0.1625 | 0.5812 | 0.1994 | llm_prompt | llm_prompt_zero | 王緯宸 |  | First zero-shot run; frozen Qwen2.5-0.5B-Instruct float32; restricted ABCD logits; symmetric off | `20261208-205924_llm_prompt_zero_59a2` |
| 0.1625 | 0.5812 | 0.1994 | llm_prompt | llm_prompt_zero | 王緯宸 |  | Zero-shot frozen Qwen; seed repeat for reporting; restricted ABCD logits; symmetric off | `20261208-210107_llm_prompt_zero_8457` |
| 0.1625 | 0.5812 | 0.1994 | llm_prompt | llm_prompt_zero | 王緯宸 |  | Zero-shot frozen Qwen; seed repeat for reporting; restricted ABCD logits; symmetric off | `20261208-210228_llm_prompt_zero_09e2` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205628_majority_abb4` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205805_majority_7a33` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205937_majority_6556` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | Full three-epoch seq2seq; best dev epoch only; final seeds42/43/44; symmetric off | `20261208-220441_hf_seq2seq_mt5_ed27` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | User-authorized acceleration: max3 epochs; early_stop_patience=1; completed_epochs=2; best_epoch=1; symmetric off. Resumed at epoch3 row9600; partial epoch3 updates discarded; train_seconds covers resumed process only. | `20261208-224904_hf_seq2seq_mt5_c02d` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | User-authorized acceleration: max3 epochs; early_stop_patience=1; completed_epochs=3; best_epoch=2; symmetric off. | `20261208-224938_hf_seq2seq_mt5_8e8e` |

## track2

| HardCons | SoftCons | wF1 | 模型 | config | 成員 | 對稱推論 | 備註 | run_id |
|---:|---:|---:|---|---|---|---|---|---|
| 0.8592 | 0.9711 | 0.7609 | neg_threshold | neg_ens_sym | 林綖宣 | ✓ | 20261225-060019_lang3_sym_f74d + 20261225-061758_neg_mdeberta_multi_lang.json | `20261225-063206_neg_ens_sym_f096` |
| 0.8484 | 0.9278 | 0.7725 | neg_threshold | neg_ens_plain | 林綖宣 |  | 20261225-055849_lang3_plain_853b + 20261225-061758_neg_mdeberta_multi_lang.json | `20261225-063203_neg_ens_plain_86a2` |
| 0.8339 | 0.8845 | 0.8186 | ensemble | ens_e1_translate_en | 蔡翔宇 |  | E1 的 6 個模型 + translate_en seed 42/43/44。mdeberta 20261221-225822_7356, 20261213-170539_0641, 20261221-230602_bff6; 語言標記三 seed 用 20261225-055849_lang3_plain_853b（權重 3）; translate_en 20261225-071159_91a5, 072500_7135, 073438_9e1f | `20261225-110307_ens_e1_translate_en_c8d9` |
| 0.8303 | 0.9134 | 0.7864 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 on | `20261212-104033_mdeberta_cons01_d86f` |
| 0.8267 | 0.9134 | 0.7905 | ensemble | lang3_sym | 林綖宣 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261225-060019_lang3_sym_f74d` |
| 0.8231 | 0.8881 | 0.7945 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=3e-5 ep=5 | `20261213-025546_mdeberta_456c` |
| 0.8231 | 0.8881 | 0.7945 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=42 | `20261213-165356_mdeberta_0c27` |
| 0.8231 | 0.8953 | 0.7883 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=44 | `20261214-022222_mdeberta_multi_lang_892e` |
| 0.8231 | 0.8736 | 0.8061 | hf_llm_lora | llm_lora | 林綖宣 |  | LoRA 微調 LLM，A/B/C/D 四選一 | `20261225-070513_llm_lora_f332` |
| 0.8195 | 0.9097 | 0.7817 | hf_cross_encoder | mdeberta_consistency | 林綖宣 | ✓ | cons_lambda=0.1 lr=3e-5 sym=true ebs=1 seed=44 | `20261215-135150_mdeberta_consistency_a5e9` |
| 0.8195 | 0.8845 | 0.7959 | ensemble | lang3_plain | 林綖宣 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261225-055849_lang3_plain_853b` |
| 0.8159 | 0.8809 | 0.7945 | ensemble | ens_mdeberta_multi_lang_3seed | 王緯宸 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261214-232643_ens_mdeberta_multi_lang_3seed_553e` |
| 0.8159 | 0.8881 | 0.7900 | ensemble | ens_mdeberta_multi_lang_3seed_cons01 | 王緯宸 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e + 20261214-141121_mdeberta_cons01_020d | `20261214-232647_ens_mdeberta_multi_lang_3seed_cons01_0e25` |
| 0.8123 | 0.8845 | 0.7744 | ensemble | ens_mdeberta_flan_multi | 王緯宸 |  | 20261212-214946_hf_cross_encoder_wang_ensemble_8bc1 + 20261212-213330_hf_seq2seq_flan_multi_1129 | `20261212-220744_ens_mdeberta_flan_multi_d1b1` |
| 0.8123 | 0.8845 | 0.7977 | ensemble | ens_final_e1 | 王緯宸 |  | Plain, equal per-model weights. 20261221-225822_mdeberta_7356 + 20261213-170539_mdeberta_0641 + 20261221-230602_mdeberta_bff6 + 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261221-231358_ens_final_e1_f265` |
| 0.8123 | 0.8736 | 0.7914 | hf_cross_encoder | mdeberta_nli | 蔡翔宇 |  | NLI init seed 42, RTX 4060 | `20261225-034645_mdeberta_nli_174b` |
| 0.8087 | 0.8736 | 0.7958 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=42 | `20261214-020010_mdeberta_multi_lang_3c7f` |
| 0.8051 | 0.8845 | 0.7851 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 |  | lin: cons01 off | `20261212-094507_mdeberta_cons01_c950` |
| 0.8051 | 0.8773 | 0.7839 | hf_cross_encoder | hf_cross_encoder_wang_ensemble | 王緯宸 |  | Independent local run for ensemble; base settings from 20261209-020747_mdeberta_b71b; FP32, batch16 grad_accum2, eval batch32; snapshot a0484667b22365f84929a935b5e50a51f71f159d | `20261212-214946_hf_cross_encoder_wang_ensemble_8bc1` |
| 0.8051 | 0.8592 | 0.7959 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=43 | `20261213-170539_mdeberta_0641` |
| 0.8051 | 0.8773 | 0.7824 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 lr3e-5 sym on RTX4060 eval_bs1 | `20261214-141121_mdeberta_cons01_020d` |
| 0.8051 | 0.8664 | 0.7929 | ensemble | ens_final_e2 | 王緯宸 |  | Plain, equal per-model weights. 20261221-225822_mdeberta_7356 + 20261213-170539_mdeberta_0641 + 20261221-230602_mdeberta_bff6 + 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e + 20261214-141121_mdeberta_cons01_020d + 20261215-135412_mdeberta_cons01_03ad + 20261215-135150_mdeberta_consistency_a5e9 | `20261221-231402_ens_final_e2_3e91` |
| 0.7978 | 0.8773 | 0.7712 | hf_cross_encoder | mdeberta | 許逸銘 |  | baseline T1-4 | `20261209-020747_mdeberta_b71b` |
| 0.7978 | 0.8845 | 0.7731 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | CP2 seed 42; Colab T4; snapshot 5893374 with float32 model initialization | `20261213-113158_mdeberta_multi_lang_4d8f` |
| 0.7978 | 0.8664 | 0.7867 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=44 | `20261213-171645_mdeberta_6eab` |
| 0.7978 | 0.8700 | 0.7797 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 lr3e-5 sym on seed43 eval_bs1 | `20261215-135412_mdeberta_cons01_03ad` |
| 0.7942 | 0.8736 | 0.7800 | hf_cross_encoder | mdeberta_cons05 | 林綖宣 | ✓ | lin: cons05 on RTX4060 eval_bs1 | `20261213-095126_mdeberta_cons05_c989` |
| 0.7942 | 0.8773 | 0.7678 | hf_cross_encoder | mdeberta_cons10 | 林綖宣 | ✓ | lin: cons10 on RTX4060 eval_bs1 | `20261214-004533_mdeberta_cons10_e5d8` |
| 0.7906 | 0.8592 | 0.7846 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=43 | `20261214-021250_mdeberta_multi_lang_9c98` |
| 0.7906 | 0.8736 | 0.7672 | hf_cross_encoder | mdeberta | 王緯宸 |  | Final ensemble input: plain seed 44 local retrain; original checkpoint not accessible | `20261221-230602_mdeberta_bff6` |
| 0.7870 | 0.8448 | 0.7794 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-073438_translate_en_9e1f` |
| 0.7870 | 0.8448 | 0.7794 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 44 | `20261225-085929_translate_en_3001` |
| 0.7834 | 0.8700 | 0.7702 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=1e-5 ep=5 | `20261213-023247_mdeberta_98d8` |
| 0.7834 | 0.8700 | 0.7852 | hf_cross_encoder | mdeberta_flip | 林綖宣 | ✓ | lin: flip sym on RTX4060 eval_bs1 | `20261214-111015_mdeberta_flip_3f56` |
| 0.7798 | 0.8448 | 0.7810 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-072500_translate_en_7135` |
| 0.7798 | 0.8448 | 0.7810 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 43 | `20261225-085040_translate_en_c3a8` |
| 0.7762 | 0.8881 | 0.7482 | hf_cross_encoder | mdeberta | 林綖宣 | ✓ | lin: sym on | `20261212-091002_mdeberta_535f` |
| 0.7762 | 0.8700 | 0.7611 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=1e-5 ep=3 | `20261213-022403_mdeberta_eb59` |
| 0.7690 | 0.8375 | 0.7720 | hf_cross_encoder | mdeberta_cons05 | 林綖宣 |  | lin: cons05 off RTX4060 eval_bs1 | `20261213-001502_mdeberta_cons05_094e` |
| 0.7690 | 0.8267 | 0.7788 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=3e-5 ep=3 | `20261213-024707_mdeberta_93c5` |
| 0.7690 | 0.8448 | 0.7625 | hf_cross_encoder | mdeberta_cons10 | 林綖宣 |  | lin: cons10 off RTX4060 eval_bs1 | `20261213-130336_mdeberta_cons10_691c` |
| 0.7690 | 0.8484 | 0.7690 | hf_cross_encoder | mdeberta | 王緯宸 |  | Final ensemble input: plain seed 42 local retrain; original checkpoint not accessible | `20261221-225822_mdeberta_7356` |
| 0.7690 | 0.8412 | 0.7798 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-071159_translate_en_91a5` |
| 0.7690 | 0.8412 | 0.7798 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 42 | `20261225-083849_translate_en_5784` |
| 0.7653 | 0.8303 | 0.7685 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=2e-5 ep=3 | `20261213-020736_mdeberta_0f96` |
| 0.7581 | 0.8339 | 0.7735 | hf_cross_encoder | mdeberta_flip | 林綖宣 |  | lin: flip sym off RTX4060 eval_bs1 | `20261214-084011_mdeberta_flip_24a2` |
| 0.7509 | 0.8412 | 0.7449 | hf_cross_encoder | mdeberta | 林綖宣 |  | lin: sym off | `20261212-083221_mdeberta_1201` |
| 0.7437 | 0.8556 | 0.7073 | hf_seq2seq | hf_seq2seq_flan_multi | 王緯宸 |  | Week 2 FLAN-T5 pooled train and dev tracks 1-4; saved model; seed42 | `20261212-213330_hf_seq2seq_flan_multi_1129` |
| 0.7365 | 0.8231 | 0.7424 | hf_cross_encoder | mdeberta_mono_t2 | 戴治心 |  | CP2 seed 42; Colab T4; snapshot 5893374 with float32 model initialization | `20261213-112636_mdeberta_mono_t2_969a` |
| 0.7292 | 0.8231 | 0.7325 | hf_cross_encoder | xlmr_large | 許逸銘 |  | xlmr-large lr=1e-5 ep=5 bs=16 ga=2 seed=42 | `20261222-022500_xlmr_large_835f` |
| 0.6715 | 0.9495 | 0.5695 | ensemble | ens_gbdt_tfidf_sym | 蔡翔宇 |  | 20261209-013925_gbdt_surface_t2_5e9c + 20261209-013931_baseline_tfidf_lr_bc7f | `20261209-014056_ens_gbdt_tfidf_sym_5dd1` |
| 0.6570 | 0.7906 | 0.6689 | hf_cross_encoder | mdeberta_multi_xlmr | 戴治心 |  | CP3 XLM-R architecture comparison, seed 42, Colab GPU, snapshot 5893374 with float32 model initialization | `20261215-082944_mdeberta_multi_xlmr_04f6` |
| 0.6354 | 0.8520 | 0.5669 | ensemble | ens_gbdt_tfidf_plain | 蔡翔宇 |  | 20261209-013919_gbdt_surface_t2_1762 + 20261209-014120_baseline_tfidf_lr_f9ee | `20261209-014133_ens_gbdt_tfidf_plain_6f00` |
| 0.6318 | 0.9422 | 0.5602 | features_gbdt | gbdt_surface_t2 | 王緯宸 | ✓ | cai: gbdt T2 sym=true | `20261209-013925_gbdt_surface_t2_5e9c` |
| 0.6245 | 0.9278 | 0.5356 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | per-track T2 sym=true | `20261208-101438_baseline_tfidf_lr_4a2f` |
| 0.6245 | 0.9242 | 0.5461 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | pipeline test | `20261208-104222_baseline_tfidf_lr_6278` |
| 0.6245 | 0.9278 | 0.5356 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | cai: tfidf T2 sym | `20261209-013931_baseline_tfidf_lr_bc7f` |
| 0.5884 | 0.8556 | 0.5472 | features_gbdt | gbdt_surface_t2 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205724_gbdt_surface_t2_c8d7` |
| 0.5884 | 0.8556 | 0.5472 | features_gbdt | gbdt_surface_t2 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205857_gbdt_surface_t2_91e4` |
| 0.5884 | 0.8556 | 0.5472 | features_gbdt | gbdt_surface_t2 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-210032_gbdt_surface_t2_0f7c` |
| 0.5884 | 0.8556 | 0.5472 | features_gbdt | gbdt_surface_t2 | 王緯宸 |  | cai: gbdt T2 sym=false | `20261209-013919_gbdt_surface_t2_1762` |
| 0.5487 | 0.7798 | 0.5190 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | per-track T2 sym=false | `20261208-101428_baseline_tfidf_lr_9312` |
| 0.5487 | 0.7798 | 0.5190 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | cai: tfidf T2 plain | `20261209-014120_baseline_tfidf_lr_f9ee` |
| 0.2671 | 0.6390 | 0.2446 | llm_prompt | llm_prompt_few | 王緯宸 |  | Complete few-shot comparison: one fixed train example per label; seed42/43/44; symmetric off | `20261208-211810_llm_prompt_few_16dc` |
| 0.2527 | 0.5993 | 0.2508 | llm_prompt | llm_prompt_few | 王緯宸 |  | Exploratory seed42 few-shot: one fixed train example per class; symmetric off | `20261208-210419_llm_prompt_few_ba97` |
| 0.2058 | 0.4007 | 0.2891 | llm_prompt | llm_prompt_few | 王緯宸 |  | Complete few-shot comparison: one fixed train example per label; seed42/43/44; symmetric off | `20261208-211600_llm_prompt_few_048a` |
| 0.1408 | 0.4260 | 0.2309 | llm_prompt | llm_prompt_zero | 王緯宸 |  | First zero-shot run; frozen Qwen2.5-0.5B-Instruct float32; restricted ABCD logits; symmetric off | `20261208-205924_llm_prompt_zero_59a2` |
| 0.1408 | 0.4260 | 0.2309 | llm_prompt | llm_prompt_zero | 王緯宸 |  | Zero-shot frozen Qwen; seed repeat for reporting; restricted ABCD logits; symmetric off | `20261208-210107_llm_prompt_zero_8457` |
| 0.1408 | 0.4260 | 0.2309 | llm_prompt | llm_prompt_zero | 王緯宸 |  | Zero-shot frozen Qwen; seed repeat for reporting; restricted ABCD logits; symmetric off | `20261208-210228_llm_prompt_zero_09e2` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t2 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205639_majority_t2_5094` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t2 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205818_majority_t2_706c` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t2 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205948_majority_t2_8bd2` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | Full three-epoch seq2seq; best dev epoch only; final seeds42/43/44; symmetric off | `20261208-220441_hf_seq2seq_mt5_ed27` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | User-authorized acceleration: max3 epochs; early_stop_patience=1; completed_epochs=2; best_epoch=1; symmetric off. Resumed at epoch3 row9600; partial epoch3 updates discarded; train_seconds covers resumed process only. | `20261208-224904_hf_seq2seq_mt5_c02d` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | User-authorized acceleration: max3 epochs; early_stop_patience=1; completed_epochs=3; best_epoch=2; symmetric off. | `20261208-224938_hf_seq2seq_mt5_8e8e` |

## track3

| HardCons | SoftCons | wF1 | 模型 | config | 成員 | 對稱推論 | 備註 | run_id |
|---:|---:|---:|---|---|---|---|---|---|
| 0.8556 | 0.9531 | 0.7512 | neg_threshold | neg_ens_sym | 林綖宣 | ✓ | 20261225-060019_lang3_sym_f74d + 20261225-061758_neg_mdeberta_multi_lang.json | `20261225-063206_neg_ens_sym_f096` |
| 0.8339 | 0.9242 | 0.7541 | neg_threshold | neg_ens_plain | 林綖宣 |  | 20261225-055849_lang3_plain_853b + 20261225-061758_neg_mdeberta_multi_lang.json | `20261225-063203_neg_ens_plain_86a2` |
| 0.8123 | 0.8953 | 0.7788 | ensemble | lang3_sym | 林綖宣 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261225-060019_lang3_sym_f74d` |
| 0.8087 | 0.8917 | 0.7751 | hf_cross_encoder | mdeberta_consistency | 林綖宣 | ✓ | cons_lambda=0.1 lr=3e-5 sym=true ebs=1 seed=44 | `20261215-135150_mdeberta_consistency_a5e9` |
| 0.7978 | 0.8592 | 0.7947 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=43 | `20261213-170539_mdeberta_0641` |
| 0.7978 | 0.8700 | 0.7735 | hf_cross_encoder | mdeberta_cons10 | 林綖宣 | ✓ | lin: cons10 on RTX4060 eval_bs1 | `20261214-004533_mdeberta_cons10_e5d8` |
| 0.7978 | 0.8628 | 0.7764 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=44 | `20261214-022222_mdeberta_multi_lang_892e` |
| 0.7942 | 0.8520 | 0.7874 | ensemble | ens_e1_translate_en | 蔡翔宇 |  | E1 的 6 個模型 + translate_en seed 42/43/44。mdeberta 20261221-225822_7356, 20261213-170539_0641, 20261221-230602_bff6; 語言標記三 seed 用 20261225-055849_lang3_plain_853b（權重 3）; translate_en 20261225-071159_91a5, 072500_7135, 073438_9e1f | `20261225-110307_ens_e1_translate_en_c8d9` |
| 0.7906 | 0.8700 | 0.7798 | ensemble | ens_mdeberta_multi_lang_3seed | 王緯宸 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261214-232643_ens_mdeberta_multi_lang_3seed_553e` |
| 0.7906 | 0.8592 | 0.7749 | hf_cross_encoder | mdeberta_nli | 蔡翔宇 |  | NLI init seed 42, RTX 4060 | `20261225-034645_mdeberta_nli_174b` |
| 0.7906 | 0.8700 | 0.7798 | ensemble | lang3_plain | 林綖宣 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261225-055849_lang3_plain_853b` |
| 0.7870 | 0.8953 | 0.7549 | hf_cross_encoder | mdeberta | 林綖宣 | ✓ | lin: sym on | `20261212-091002_mdeberta_535f` |
| 0.7870 | 0.8628 | 0.7717 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=43 | `20261214-021250_mdeberta_multi_lang_9c98` |
| 0.7870 | 0.8556 | 0.7785 | ensemble | ens_final_e1 | 王緯宸 |  | Plain, equal per-model weights. 20261221-225822_mdeberta_7356 + 20261213-170539_mdeberta_0641 + 20261221-230602_mdeberta_bff6 + 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261221-231358_ens_final_e1_f265` |
| 0.7870 | 0.8592 | 0.7810 | ensemble | ens_final_e2 | 王緯宸 |  | Plain, equal per-model weights. 20261221-225822_mdeberta_7356 + 20261213-170539_mdeberta_0641 + 20261221-230602_mdeberta_bff6 + 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e + 20261214-141121_mdeberta_cons01_020d + 20261215-135412_mdeberta_cons01_03ad + 20261215-135150_mdeberta_consistency_a5e9 | `20261221-231402_ens_final_e2_3e91` |
| 0.7834 | 0.8448 | 0.7745 | hf_cross_encoder | mdeberta_cons10 | 林綖宣 |  | lin: cons10 off RTX4060 eval_bs1 | `20261213-130336_mdeberta_cons10_691c` |
| 0.7834 | 0.8664 | 0.7625 | ensemble | ens_mdeberta_multi_lang_3seed_cons01 | 王緯宸 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e + 20261214-141121_mdeberta_cons01_020d | `20261214-232647_ens_mdeberta_multi_lang_3seed_cons01_0e25` |
| 0.7834 | 0.8773 | 0.7553 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 lr3e-5 sym on seed43 eval_bs1 | `20261215-135412_mdeberta_cons01_03ad` |
| 0.7834 | 0.8556 | 0.7695 | hf_cross_encoder | mdeberta | 王緯宸 |  | Final ensemble input: plain seed 44 local retrain; original checkpoint not accessible | `20261221-230602_mdeberta_bff6` |
| 0.7798 | 0.8448 | 0.7506 | hf_cross_encoder | mdeberta_mono_t3 | 戴治心 |  | CP2 seed 42; Colab T4; snapshot 5893374 with float32 model initialization | `20261213-112917_mdeberta_mono_t3_3146` |
| 0.7798 | 0.8520 | 0.7533 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=44 | `20261213-171645_mdeberta_6eab` |
| 0.7762 | 0.8700 | 0.7557 | hf_cross_encoder | hf_cross_encoder_wang_ensemble | 王緯宸 |  | Independent local run for ensemble; base settings from 20261209-020747_mdeberta_b71b; FP32, batch16 grad_accum2, eval batch32; snapshot a0484667b22365f84929a935b5e50a51f71f159d | `20261212-214946_hf_cross_encoder_wang_ensemble_8bc1` |
| 0.7762 | 0.8700 | 0.7580 | hf_cross_encoder | mdeberta_cons05 | 林綖宣 | ✓ | lin: cons05 on RTX4060 eval_bs1 | `20261213-095126_mdeberta_cons05_c989` |
| 0.7762 | 0.8592 | 0.7666 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | CP2 seed 42; Colab T4; snapshot 5893374 with float32 model initialization | `20261213-113158_mdeberta_multi_lang_4d8f` |
| 0.7762 | 0.8664 | 0.7545 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 lr3e-5 sym on RTX4060 eval_bs1 | `20261214-141121_mdeberta_cons01_020d` |
| 0.7726 | 0.8773 | 0.7341 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 on | `20261212-104033_mdeberta_cons01_d86f` |
| 0.7726 | 0.8556 | 0.7606 | ensemble | ens_mdeberta_flan_multi | 王緯宸 |  | 20261212-214946_hf_cross_encoder_wang_ensemble_8bc1 + 20261212-213330_hf_seq2seq_flan_multi_1129 | `20261212-220744_ens_mdeberta_flan_multi_d1b1` |
| 0.7653 | 0.8592 | 0.7540 | hf_cross_encoder | mdeberta | 林綖宣 |  | lin: sym off | `20261212-083221_mdeberta_1201` |
| 0.7617 | 0.8448 | 0.7550 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=1e-5 ep=5 | `20261213-023247_mdeberta_98d8` |
| 0.7617 | 0.8375 | 0.7520 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-072500_translate_en_7135` |
| 0.7617 | 0.8375 | 0.7520 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 43 | `20261225-085040_translate_en_c3a8` |
| 0.7581 | 0.8303 | 0.7481 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=1e-5 ep=3 | `20261213-022403_mdeberta_eb59` |
| 0.7581 | 0.8448 | 0.7580 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=42 | `20261214-020010_mdeberta_multi_lang_3c7f` |
| 0.7581 | 0.8303 | 0.7550 | hf_cross_encoder | mdeberta_flip | 林綖宣 | ✓ | lin: flip sym on RTX4060 eval_bs1 | `20261214-111015_mdeberta_flip_3f56` |
| 0.7545 | 0.8448 | 0.7447 | hf_cross_encoder | mdeberta | 許逸銘 |  | baseline T1-4 | `20261209-020747_mdeberta_b71b` |
| 0.7545 | 0.8087 | 0.7596 | hf_cross_encoder | mdeberta_flip | 林綖宣 |  | lin: flip sym off RTX4060 eval_bs1 | `20261214-084011_mdeberta_flip_24a2` |
| 0.7545 | 0.8520 | 0.7441 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-073438_translate_en_9e1f` |
| 0.7545 | 0.8520 | 0.7441 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 44 | `20261225-085929_translate_en_3001` |
| 0.7509 | 0.8267 | 0.7567 | hf_cross_encoder | mdeberta_cons05 | 林綖宣 |  | lin: cons05 off RTX4060 eval_bs1 | `20261213-001502_mdeberta_cons05_094e` |
| 0.7509 | 0.8267 | 0.7609 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=3e-5 ep=5 | `20261213-025546_mdeberta_456c` |
| 0.7509 | 0.8267 | 0.7609 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=42 | `20261213-165356_mdeberta_0c27` |
| 0.7509 | 0.8195 | 0.7569 | hf_cross_encoder | mdeberta | 王緯宸 |  | Final ensemble input: plain seed 42 local retrain; original checkpoint not accessible | `20261221-225822_mdeberta_7356` |
| 0.7509 | 0.8267 | 0.7514 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-071159_translate_en_91a5` |
| 0.7509 | 0.8267 | 0.7514 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 42 | `20261225-083849_translate_en_5784` |
| 0.7473 | 0.8195 | 0.7408 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 |  | lin: cons01 off | `20261212-094507_mdeberta_cons01_c950` |
| 0.7401 | 0.8267 | 0.7595 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=3e-5 ep=3 | `20261213-024707_mdeberta_93c5` |
| 0.7148 | 0.7906 | 0.7379 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=2e-5 ep=3 | `20261213-020736_mdeberta_0f96` |
| 0.7148 | 0.8014 | 0.7223 | hf_cross_encoder | xlmr_large | 許逸銘 |  | xlmr-large lr=1e-5 ep=5 bs=16 ga=2 seed=42 | `20261222-022500_xlmr_large_835f` |
| 0.7112 | 0.7978 | 0.7268 | hf_llm_lora | llm_lora | 林綖宣 |  | LoRA 微調 LLM，A/B/C/D 四選一 | `20261225-070513_llm_lora_f332` |
| 0.6787 | 0.9531 | 0.5679 | ensemble | ens_gbdt_tfidf_sym | 蔡翔宇 |  | 20261209-013947_gbdt_surface_t3_c37f + 20261209-013952_baseline_tfidf_lr_9c4a | `20261209-014057_ens_gbdt_tfidf_sym_2e11` |
| 0.6787 | 0.8123 | 0.6531 | hf_cross_encoder | mdeberta_multi_xlmr | 戴治心 |  | CP3 XLM-R architecture comparison, seed 42, Colab GPU, snapshot 5893374 with float32 model initialization | `20261215-082944_mdeberta_multi_xlmr_04f6` |
| 0.6390 | 0.9061 | 0.5457 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | per-track T3 sym=true | `20261208-101500_baseline_tfidf_lr_a784` |
| 0.6390 | 0.9061 | 0.5457 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | cai: tfidf T3 sym | `20261209-013952_baseline_tfidf_lr_9c4a` |
| 0.6173 | 0.8375 | 0.5635 | ensemble | ens_gbdt_tfidf_plain | 蔡翔宇 |  | 20261209-013942_gbdt_surface_t3_93b4 + 20261209-014135_baseline_tfidf_lr_e4ee | `20261209-014144_ens_gbdt_tfidf_plain_be48` |
| 0.6065 | 0.9097 | 0.5121 | features_gbdt | gbdt_surface_t3 | 王緯宸 | ✓ | cai: gbdt T3 sym=true | `20261209-013947_gbdt_surface_t3_c37f` |
| 0.6065 | 0.7184 | 0.6285 | hf_seq2seq | hf_seq2seq_flan_multi | 王緯宸 |  | Week 2 FLAN-T5 pooled train and dev tracks 1-4; saved model; seed42 | `20261212-213330_hf_seq2seq_flan_multi_1129` |
| 0.5632 | 0.7870 | 0.5341 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | per-track T3 sym=false | `20261208-101449_baseline_tfidf_lr_fd36` |
| 0.5632 | 0.8520 | 0.4996 | features_gbdt | gbdt_surface_t3 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205737_gbdt_surface_t3_9a59` |
| 0.5632 | 0.8520 | 0.4996 | features_gbdt | gbdt_surface_t3 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205909_gbdt_surface_t3_73a2` |
| 0.5632 | 0.8520 | 0.4996 | features_gbdt | gbdt_surface_t3 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-210044_gbdt_surface_t3_ecaf` |
| 0.5632 | 0.8520 | 0.4996 | features_gbdt | gbdt_surface_t3 | 王緯宸 |  | cai: gbdt T3 sym=false | `20261209-013942_gbdt_surface_t3_93b4` |
| 0.5632 | 0.7870 | 0.5341 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | cai: tfidf T3 plain | `20261209-014135_baseline_tfidf_lr_e4ee` |
| 0.1516 | 0.4188 | 0.2447 | llm_prompt | llm_prompt_few | 王緯宸 |  | Exploratory seed42 few-shot: one fixed train example per class; symmetric off | `20261208-210419_llm_prompt_few_ba97` |
| 0.1047 | 0.3105 | 0.2210 | llm_prompt | llm_prompt_few | 王緯宸 |  | Complete few-shot comparison: one fixed train example per label; seed42/43/44; symmetric off | `20261208-211810_llm_prompt_few_16dc` |
| 0.0686 | 0.2563 | 0.1981 | llm_prompt | llm_prompt_zero | 王緯宸 |  | First zero-shot run; frozen Qwen2.5-0.5B-Instruct float32; restricted ABCD logits; symmetric off | `20261208-205924_llm_prompt_zero_59a2` |
| 0.0686 | 0.2563 | 0.1981 | llm_prompt | llm_prompt_zero | 王緯宸 |  | Zero-shot frozen Qwen; seed repeat for reporting; restricted ABCD logits; symmetric off | `20261208-210107_llm_prompt_zero_8457` |
| 0.0686 | 0.2563 | 0.1981 | llm_prompt | llm_prompt_zero | 王緯宸 |  | Zero-shot frozen Qwen; seed repeat for reporting; restricted ABCD logits; symmetric off | `20261208-210228_llm_prompt_zero_09e2` |
| 0.0397 | 0.1047 | 0.2179 | llm_prompt | llm_prompt_few | 王緯宸 |  | Complete few-shot comparison: one fixed train example per label; seed42/43/44; symmetric off | `20261208-211600_llm_prompt_few_048a` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t3 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205650_majority_t3_3eb7` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t3 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205825_majority_t3_85b6` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t3 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205959_majority_t3_10c2` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | Full three-epoch seq2seq; best dev epoch only; final seeds42/43/44; symmetric off | `20261208-220441_hf_seq2seq_mt5_ed27` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | User-authorized acceleration: max3 epochs; early_stop_patience=1; completed_epochs=2; best_epoch=1; symmetric off. Resumed at epoch3 row9600; partial epoch3 updates discarded; train_seconds covers resumed process only. | `20261208-224904_hf_seq2seq_mt5_c02d` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | User-authorized acceleration: max3 epochs; early_stop_patience=1; completed_epochs=3; best_epoch=2; symmetric off. | `20261208-224938_hf_seq2seq_mt5_8e8e` |

## track4

| HardCons | SoftCons | wF1 | 模型 | config | 成員 | 對稱推論 | 備註 | run_id |
|---:|---:|---:|---|---|---|---|---|---|
| 0.8556 | 0.9693 | 0.7470 | neg_threshold | neg_ens_sym | 林綖宣 | ✓ | 20261225-060019_lang3_sym_f74d + 20261225-061758_neg_mdeberta_multi_lang.json | `20261225-063206_neg_ens_sym_f096` |
| 0.8303 | 0.9266 | 0.7507 | neg_threshold | neg_ens_plain | 林綖宣 |  | 20261225-055849_lang3_plain_853b + 20261225-061758_neg_mdeberta_multi_lang.json | `20261225-063203_neg_ens_plain_86a2` |
| 0.7996 | 0.8646 | 0.7890 | ensemble | ens_e1_translate_en | 蔡翔宇 |  | E1 的 6 個模型 + translate_en seed 42/43/44。mdeberta 20261221-225822_7356, 20261213-170539_0641, 20261221-230602_bff6; 語言標記三 seed 用 20261225-055849_lang3_plain_853b（權重 3）; translate_en 20261225-071159_91a5, 072500_7135, 073438_9e1f | `20261225-110307_ens_e1_translate_en_c8d9` |
| 0.7990 | 0.8875 | 0.7656 | ensemble | lang3_sym | 林綖宣 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261225-060019_lang3_sym_f74d` |
| 0.7984 | 0.8923 | 0.7627 | hf_cross_encoder | mdeberta_consistency | 林綖宣 | ✓ | cons_lambda=0.1 lr=3e-5 sym=true ebs=1 seed=44 | `20261215-135150_mdeberta_consistency_a5e9` |
| 0.7864 | 0.8616 | 0.7721 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-073438_translate_en_9e1f` |
| 0.7864 | 0.8616 | 0.7721 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 44 | `20261225-085929_translate_en_3001` |
| 0.7858 | 0.8604 | 0.7577 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=44 | `20261214-022222_mdeberta_multi_lang_892e` |
| 0.7822 | 0.8923 | 0.7451 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 on | `20261212-104033_mdeberta_cons01_d86f` |
| 0.7810 | 0.8730 | 0.7565 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 lr3e-5 sym on RTX4060 eval_bs1 | `20261214-141121_mdeberta_cons01_020d` |
| 0.7810 | 0.8556 | 0.7676 | ensemble | ens_final_e2 | 王緯宸 |  | Plain, equal per-model weights. 20261221-225822_mdeberta_7356 + 20261213-170539_mdeberta_0641 + 20261221-230602_mdeberta_bff6 + 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e + 20261214-141121_mdeberta_cons01_020d + 20261215-135412_mdeberta_cons01_03ad + 20261215-135150_mdeberta_consistency_a5e9 | `20261221-231402_ens_final_e2_3e91` |
| 0.7798 | 0.8580 | 0.7659 | ensemble | lang3_plain | 林綖宣 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261225-055849_lang3_plain_853b` |
| 0.7792 | 0.8580 | 0.7655 | ensemble | ens_mdeberta_multi_lang_3seed | 王緯宸 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261214-232643_ens_mdeberta_multi_lang_3seed_553e` |
| 0.7792 | 0.8658 | 0.7587 | ensemble | ens_mdeberta_multi_lang_3seed_cons01 | 王緯宸 |  | 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e + 20261214-141121_mdeberta_cons01_020d | `20261214-232647_ens_mdeberta_multi_lang_3seed_cons01_0e25` |
| 0.7792 | 0.8448 | 0.7851 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-071159_translate_en_91a5` |
| 0.7792 | 0.8448 | 0.7851 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 42 | `20261225-083849_translate_en_5784` |
| 0.7768 | 0.8676 | 0.7497 | hf_cross_encoder | hf_cross_encoder_wang_ensemble | 王緯宸 |  | Independent local run for ensemble; base settings from 20261209-020747_mdeberta_b71b; FP32, batch16 grad_accum2, eval batch32; snapshot a0484667b22365f84929a935b5e50a51f71f159d | `20261212-214946_hf_cross_encoder_wang_ensemble_8bc1` |
| 0.7768 | 0.8688 | 0.7480 | ensemble | ens_mdeberta_flan_multi | 王緯宸 |  | 20261212-214946_hf_cross_encoder_wang_ensemble_8bc1 + 20261212-213330_hf_seq2seq_flan_multi_1129 | `20261212-220744_ens_mdeberta_flan_multi_d1b1` |
| 0.7768 | 0.8532 | 0.7660 | ensemble | ens_final_e1 | 王緯宸 |  | Plain, equal per-model weights. 20261221-225822_mdeberta_7356 + 20261213-170539_mdeberta_0641 + 20261221-230602_mdeberta_bff6 + 20261214-020010_mdeberta_multi_lang_3c7f + 20261214-021250_mdeberta_multi_lang_9c98 + 20261214-022222_mdeberta_multi_lang_892e | `20261221-231358_ens_final_e1_f265` |
| 0.7738 | 0.8562 | 0.7650 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | CP2 seed 42; Colab T4; snapshot 5893374 with float32 model initialization | `20261213-113158_mdeberta_multi_lang_4d8f` |
| 0.7720 | 0.8345 | 0.7768 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final e0f8d17 Colab T4 | `20261225-072500_translate_en_7135` |
| 0.7720 | 0.8345 | 0.7768 | hf_translate_en | translate_en | 戴治心 |  | G5 dai/final ddbffe7 Colab T4 checkpoint recovery, seed 43 | `20261225-085040_translate_en_c3a8` |
| 0.7696 | 0.8791 | 0.7412 | hf_cross_encoder | mdeberta | 林綖宣 | ✓ | lin: sym on | `20261212-091002_mdeberta_535f` |
| 0.7641 | 0.8628 | 0.7399 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 | ✓ | lin: cons01 lr3e-5 sym on seed43 eval_bs1 | `20261215-135412_mdeberta_cons01_03ad` |
| 0.7629 | 0.8472 | 0.7512 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=44 | `20261213-171645_mdeberta_6eab` |
| 0.7623 | 0.8466 | 0.7552 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=3e-5 ep=5 | `20261213-025546_mdeberta_456c` |
| 0.7623 | 0.8466 | 0.7552 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=42 | `20261213-165356_mdeberta_0c27` |
| 0.7605 | 0.8406 | 0.7589 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=43 | `20261214-021250_mdeberta_multi_lang_9c98` |
| 0.7581 | 0.8339 | 0.7579 | hf_cross_encoder | mdeberta_nli | 蔡翔宇 |  | NLI init seed 42, RTX 4060 | `20261225-034645_mdeberta_nli_174b` |
| 0.7563 | 0.8496 | 0.7454 | hf_cross_encoder | mdeberta | 許逸銘 |  | baseline T1-4 | `20261209-020747_mdeberta_b71b` |
| 0.7563 | 0.8508 | 0.7462 | hf_cross_encoder | mdeberta_cons01 | 林綖宣 |  | lin: cons01 off | `20261212-094507_mdeberta_cons01_c950` |
| 0.7533 | 0.8436 | 0.7432 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=1e-5 ep=5 | `20261213-023247_mdeberta_98d8` |
| 0.7533 | 0.8309 | 0.7533 | hf_cross_encoder | mdeberta | 許逸銘 |  | best lr=3e-5 ep=5 seed=43 | `20261213-170539_mdeberta_0641` |
| 0.7521 | 0.8315 | 0.7505 | hf_cross_encoder | mdeberta | 王緯宸 |  | Final ensemble input: plain seed 42 local retrain; original checkpoint not accessible | `20261221-225822_mdeberta_7356` |
| 0.7515 | 0.8387 | 0.7482 | hf_cross_encoder | mdeberta_multi_lang | 戴治心 |  | multi_lang lr=3e-5 ep=5 seed=42 | `20261214-020010_mdeberta_multi_lang_3c7f` |
| 0.7515 | 0.8381 | 0.7459 | hf_cross_encoder | mdeberta | 王緯宸 |  | Final ensemble input: plain seed 44 local retrain; original checkpoint not accessible | `20261221-230602_mdeberta_bff6` |
| 0.7455 | 0.8478 | 0.7335 | hf_cross_encoder | mdeberta_cons05 | 林綖宣 | ✓ | lin: cons05 on RTX4060 eval_bs1 | `20261213-095126_mdeberta_cons05_c989` |
| 0.7455 | 0.8351 | 0.7345 | hf_cross_encoder | mdeberta_cons10 | 林綖宣 | ✓ | lin: cons10 on RTX4060 eval_bs1 | `20261214-004533_mdeberta_cons10_e5d8` |
| 0.7395 | 0.8303 | 0.7391 | hf_cross_encoder | mdeberta | 林綖宣 |  | lin: sym off | `20261212-083221_mdeberta_1201` |
| 0.7383 | 0.8261 | 0.7433 | hf_cross_encoder | mdeberta_flip | 林綖宣 | ✓ | lin: flip sym on RTX4060 eval_bs1 | `20261214-111015_mdeberta_flip_3f56` |
| 0.7359 | 0.8345 | 0.7238 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=1e-5 ep=3 | `20261213-022403_mdeberta_eb59` |
| 0.7268 | 0.8039 | 0.7355 | hf_cross_encoder | mdeberta_cons10 | 林綖宣 |  | lin: cons10 off RTX4060 eval_bs1 | `20261213-130336_mdeberta_cons10_691c` |
| 0.7262 | 0.8135 | 0.7387 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=2e-5 ep=3 | `20261213-020736_mdeberta_0f96` |
| 0.7148 | 0.7966 | 0.7302 | hf_cross_encoder | mdeberta_cons05 | 林綖宣 |  | lin: cons05 off RTX4060 eval_bs1 | `20261213-001502_mdeberta_cons05_094e` |
| 0.7094 | 0.7840 | 0.7406 | hf_cross_encoder | mdeberta_flip | 林綖宣 |  | lin: flip sym off RTX4060 eval_bs1 | `20261214-084011_mdeberta_flip_24a2` |
| 0.7052 | 0.7858 | 0.7398 | hf_cross_encoder | mdeberta | 許逸銘 |  | grid lr=3e-5 ep=3 | `20261213-024707_mdeberta_93c5` |
| 0.6871 | 0.7852 | 0.6997 | hf_cross_encoder | xlmr_large | 許逸銘 |  | xlmr-large lr=1e-5 ep=5 bs=16 ga=2 seed=42 | `20261222-022500_xlmr_large_835f` |
| 0.6817 | 0.7419 | 0.7198 | hf_llm_lora | llm_lora | 林綖宣 |  | LoRA 微調 LLM，A/B/C/D 四選一 | `20261225-070513_llm_lora_f332` |
| 0.6474 | 0.9513 | 0.5417 | ensemble | ens_gbdt_tfidf_sym | 蔡翔宇 |  | 20261209-014012_gbdt_surface_t4_4292 + 20261209-014024_baseline_tfidf_lr_d26b | `20261209-014059_ens_gbdt_tfidf_sym_a58b` |
| 0.6384 | 0.7822 | 0.6318 | hf_cross_encoder | mdeberta_multi_xlmr | 戴治心 |  | CP3 XLM-R architecture comparison, seed 42, Colab GPU, snapshot 5893374 with float32 model initialization | `20261215-082944_mdeberta_multi_xlmr_04f6` |
| 0.6203 | 0.7521 | 0.6339 | hf_seq2seq | hf_seq2seq_flan_multi | 王緯宸 |  | Week 2 FLAN-T5 pooled train and dev tracks 1-4; saved model; seed42 | `20261212-213330_hf_seq2seq_flan_multi_1129` |
| 0.6101 | 0.9140 | 0.5350 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | per-track T4 sym=true | `20261208-101534_baseline_tfidf_lr_bd1c` |
| 0.6101 | 0.9140 | 0.5350 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 | ✓ | cai: tfidf T4 sym | `20261209-014024_baseline_tfidf_lr_d26b` |
| 0.5860 | 0.8339 | 0.5396 | ensemble | ens_gbdt_tfidf_plain | 蔡翔宇 |  | 20261209-014002_gbdt_surface_t4_068a + 20261209-014145_baseline_tfidf_lr_b460 | `20261209-014211_ens_gbdt_tfidf_plain_4196` |
| 0.5818 | 0.9771 | 0.4301 | features_gbdt | gbdt_surface_t4 | 王緯宸 | ✓ | cai: gbdt T4 sym=true | `20261209-014012_gbdt_surface_t4_4292` |
| 0.5566 | 0.9097 | 0.4303 | features_gbdt | gbdt_surface_t4 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-210057_gbdt_surface_t4_bcde` |
| 0.5560 | 0.9164 | 0.4259 | features_gbdt | gbdt_surface_t4 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205749_gbdt_surface_t4_4304` |
| 0.5560 | 0.9164 | 0.4259 | features_gbdt | gbdt_surface_t4 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205921_gbdt_surface_t4_9f15` |
| 0.5560 | 0.9164 | 0.4259 | features_gbdt | gbdt_surface_t4 | 王緯宸 |  | cai: gbdt T4 sym=false | `20261209-014002_gbdt_surface_t4_068a` |
| 0.5463 | 0.7924 | 0.5297 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | per-track T4 sym=false | `20261208-101509_baseline_tfidf_lr_49e7` |
| 0.5463 | 0.7924 | 0.5297 | tfidf_lr | baseline_tfidf_lr | 蔡翔宇 |  | cai: tfidf T4 plain | `20261209-014145_baseline_tfidf_lr_b460` |
| 0.2082 | 0.5361 | 0.2567 | llm_prompt | llm_prompt_few | 王緯宸 |  | Exploratory seed42 few-shot: one fixed train example per class; symmetric off | `20261208-210419_llm_prompt_few_ba97` |
| 0.1895 | 0.5337 | 0.2163 | llm_prompt | llm_prompt_few | 王緯宸 |  | Complete few-shot comparison: one fixed train example per label; seed42/43/44; symmetric off | `20261208-211810_llm_prompt_few_16dc` |
| 0.1408 | 0.3105 | 0.2606 | llm_prompt | llm_prompt_few | 王緯宸 |  | Complete few-shot comparison: one fixed train example per label; seed42/43/44; symmetric off | `20261208-211600_llm_prompt_few_048a` |
| 0.0698 | 0.2100 | 0.2060 | llm_prompt | llm_prompt_zero | 王緯宸 |  | First zero-shot run; frozen Qwen2.5-0.5B-Instruct float32; restricted ABCD logits; symmetric off | `20261208-205924_llm_prompt_zero_59a2` |
| 0.0698 | 0.2100 | 0.2060 | llm_prompt | llm_prompt_zero | 王緯宸 |  | Zero-shot frozen Qwen; seed repeat for reporting; restricted ABCD logits; symmetric off | `20261208-210107_llm_prompt_zero_8457` |
| 0.0698 | 0.2100 | 0.2060 | llm_prompt | llm_prompt_zero | 王緯宸 |  | Zero-shot frozen Qwen; seed repeat for reporting; restricted ABCD logits; symmetric off | `20261208-210228_llm_prompt_zero_09e2` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t4 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205701_majority_t4_381a` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t4 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-205833_majority_t4_b016` |
| 0.0000 | 0.0000 | 0.1287 | majority | majority_t4 | 王緯宸 |  | Independent track; CP1 feature reconstruction; symmetric off; author identity corrected before this reproducible rerun | `20261208-210010_majority_t4_7280` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | Full three-epoch seq2seq; best dev epoch only; final seeds42/43/44; symmetric off | `20261208-220441_hf_seq2seq_mt5_ed27` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | User-authorized acceleration: max3 epochs; early_stop_patience=1; completed_epochs=2; best_epoch=1; symmetric off. Resumed at epoch3 row9600; partial epoch3 updates discarded; train_seconds covers resumed process only. | `20261208-224904_hf_seq2seq_mt5_c02d` |
| 0.0000 | 0.0000 | 0.1287 | hf_seq2seq | hf_seq2seq_mt5 | 王緯宸 |  | User-authorized acceleration: max3 epochs; early_stop_patience=1; completed_epochs=3; best_epoch=2; symmetric off. | `20261208-224938_hf_seq2seq_mt5_8e8e` |
