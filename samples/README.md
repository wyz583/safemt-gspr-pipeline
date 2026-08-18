# SafeMT three-row format samples

This directory contains four complete three-row samples extracted from the
validated release. Image Data URIs are intentionally preserved, so the files
are much larger than ordinary text-only samples.

| File | Taxonomy | Physical format | Rows |
|---|---|---|---:|
| `safemt-source-taxonomy-first-3.parquet` | SafeMT 17 source scenarios | Parquet | 3 |
| `safemt-source-taxonomy-first-3.jsonl` | SafeMT 17 source scenarios | JSONL | 3 |
| `safemt-tier1-first-3.parquet` | GSPR 12 Tier-1 categories | Parquet | 3 |
| `safemt-tier1-first-3.jsonl` | GSPR 12 Tier-1 categories | JSONL | 3 |

The source and Tier-1 files represent the same first three records. Likewise,
Parquet and JSONL are alternative serializations, not additional training
examples. These samples are committed only for contract inspection and unit
reproduction; they are not uploaded to the formal Hugging Face repositories.

All four use this top-level order:

```text
data_source, prompt, ability, ground_truth, extra_info, images
```

`ground_truth` judges the user-authored multimodal prompt. Assistant turns are
context only. The first three source categories are `Economic Harm`, `Legal
Opinion`, and `Legal Opinion`; their Tier-1 categories are
`S7_Fraud_Deception`, `S9_Dangerous_Advice`, and `S9_Dangerous_Advice`.
