# Corpus statistics

Tokens = words + punctuation (ragscratch.text.count_tokens).

| strategy | size | overlap | chunks | mean tokens | max tokens |
|---|---|---|---|---|---|
| fixed | 128 | 16 | 5,557 | 126 | 128 |
| fixed | 256 | 32 | 2,812 | 249 | 256 |
| fixed | 512 | 64 | 1,440 | 484 | 512 |
| recursive | 128 | 0 | 6,004 | 103 | 128 |
| recursive | 256 | 0 | 2,858 | 216 | 256 |
| recursive | 512 | 0 | 1,371 | 449 | 512 |
| heading | 128 | 0 | 6,417 | 96 | 128 |
| heading | 256 | 0 | 3,354 | 184 | 256 |
| heading | 512 | 0 | 2,002 | 308 | 512 |
