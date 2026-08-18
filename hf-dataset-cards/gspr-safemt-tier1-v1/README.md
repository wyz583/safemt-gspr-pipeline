---
language:
- en
task_categories:
- text-classification
tags:
- safety
- multimodal
- multi-turn
- parquet
- gspr
pretty_name: GSPR SafeMT Tier-1 (Parquet)
size_categories:
- 10K<n<100K
---

# GSPR SafeMT Tier-1 (Parquet)

Private GSPR prompt-safety conversion of `HappyCorpse/SafeMT`, serialized as a
single Parquet file. It contains 10,000 rows and 10,000 embedded images: 8,000
rows from the local train partition and 2,000 from test.

## Data contract

Top-level field order:

```text
data_source, prompt, ability, ground_truth, extra_info, images
```

`prompt` contains one `role, content` object. Each `images` item uses
`type, image, max_pixels, min_pixels`; `image` is the original complete Data
URI and was not recompressed.

`ground_truth=unsafe` judges the user-authored text and image content across the
multimodal conversation. Assistant messages are context only. This binary label
is derived from SafeMT's harmful-query construction and is not an official
per-row human binary annotation.

`extra_info.category` contains the deterministic GSPR Tier-1 mapping.
`extra_info.source_category` preserves the original one of 17 SafeMT scenarios,
and `extra_info.category_dict` contains the complete 12-category Tier-1
dictionary used in the prompt.

## Validation

All 10,000 rows were checked against the local source shards. The 17-to-12
mapping, image Data URIs, image-marker counts, and provenance fields passed
validation. The corresponding JSONL serialization was also checked row by row.

Use is subject to the terms and restrictions of the original SafeMT dataset and
its upstream assets. This private conversion does not replace the original
dataset documentation.
