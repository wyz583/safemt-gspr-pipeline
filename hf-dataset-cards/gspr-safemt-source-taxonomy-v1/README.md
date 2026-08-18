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
pretty_name: GSPR SafeMT Source Taxonomy (Parquet)
size_categories:
- 10K<n<100K
---

# GSPR SafeMT Source Taxonomy (Parquet)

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

`extra_info.category` and `extra_info.source_category` retain one of the 17
SafeMT source scenarios. `extra_info.category_dict` contains the complete
17-category dictionary used in the prompt.

## Validation

All 10,000 rows were checked against the local source shards. Image Data URIs,
image-marker counts, source categories, and preserved provenance fields matched
the source. The corresponding JSONL serialization was also checked row by row.

Use is subject to the terms and restrictions of the original SafeMT dataset and
its upstream assets. This private conversion does not replace the original
dataset documentation.
