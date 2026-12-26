# Происхождение файлов / Provenance

Восстановлено 26 декабря 2026 года из авторизованного аккаунта Kaggle Really World. Исходные ноутбуки приватные, ссылки требуют доступа к аккаунту. Метрики берутся из оригинального сохранённого вывода, а время запуска из интерфейса Kaggle, не из новой тренировки.

| Notebook | Kaggle version |
|---|---|
| [R10_CPU_AUDIT](https://www.kaggle.com/code/reallyworld/r10-cpu-audit?scriptVersionId=385418151) | 385418151 |
| [R13_01_DATA_1B_CPU](https://www.kaggle.com/code/reallyworld/r13-01-data-1b-cpu?scriptVersionId=385837407) | 385837407 |
| [R13_03_SFT_DATA_CPU](https://www.kaggle.com/code/reallyworld/r13-03-sft-data-cpu?scriptVersionId=385850021) | 385850021 |
| [R13_04_SHALLOW_PRETRAIN_GPU](https://www.kaggle.com/code/reallyworld/r13-04-shallow-pretrain-gpu?scriptVersionId=385949227) | 385949227 |
| [R13_05_SHALLOW_SFT_GPU](https://www.kaggle.com/code/reallyworld/r13-05-shallow-sft-gpu?scriptVersionId=386190048) | 386190048 |
| [R14_01_DENSE50_MATCHED_GPU](https://www.kaggle.com/code/reallyworld/r14-01-dense50-matched-gpu?scriptVersionId=386202410) | 386202410 |
| [R14_02_DENSE50_SFT_GPU](https://www.kaggle.com/code/reallyworld/r14-02-dense50-sft-gpu?scriptVersionId=386391645) | 386391645 |

`core.py` and `train.py` were extracted as UTF-8 string literals from the downloaded R10 notebook, without executing the notebook. Both byte sequences match the SHA-256 assertions in the original R13 and R14 pretrain notebooks. They are not rewritten or reconstructed approximations. The entire R10 audit notebook is excluded from this package because it is not needed to run the architecture and was marked private due to source-text excerpts in the audit.

The six included `.ipynb` files are direct downloads with unchanged bytes. Their digest manifest is SHA256SUMS. Original output records include completed training, 53,710 pretraining steps per model, and successful causal and KV-cache tests. For ShallowWide50, cache maximum absolute logit difference was 2.2888e-5; Dense50 9.5367e-6 (both causal differences 0). Both SFT runs completed 6,032 steps and selected epoch 3 by example-weighted validation NLL.

Local verification checks byte integrity and Python syntax only. PyTorch is not installed in the recovery environment, so forward/backward was not rerun. Original tokenizer was visible in the Kaggle output but the file download did not complete. No training corpus, model weights, raw audit excerpts, or dataset redistribution license are included.

The original code has alternative architectures including experimental MoE. The result discussed here is the dense `shallow_wide50` configuration only. No license to reuse code is declared here until the project owner selects one.
