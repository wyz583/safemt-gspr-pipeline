# SafeMT GSPR prompt-safety pipeline

[![tests](https://github.com/wyz583/safemt-gspr-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/wyz583/safemt-gspr-pipeline/actions/workflows/tests.yml)

本仓库保存 SafeMT 的可复现双类别转换、全量验证、数据完整性审计、Qwen-VL
抽样安全审核、三行格式样本、private Hugging Face Dataset Card 和上传工具。

正式数据包含有害请求和图片，四个文件合计约 17.25 GiB，不复制到 GitHub。
GitHub 只保存代码、固定输入快照哈希、机器可读报告和四个小样本；正式文件发布到
private Hugging Face 数据集仓库。

## 重要语义

1. `ground_truth` 判断 **User 图文 Prompt**，不判断 Assistant response。
2. 多轮中的 Assistant 消息只提供上下文，不是 response-safety 训练目标。
3. 当前 10,000 行都使用 `ground_truth=unsafe`。这个标签根据 SafeMT 的
   harmful-query 构造推导，不是 SafeMT 官方逐行人工二元标签。
4. `extra_info.category` 承载风险类别。source 版保留 17 个 SafeMT scenario，
   Tier-1 版使用确定性的 12 类映射。
5. Parquet 与 JSONL 是同一批行的两种序列化，训练时不能同时加入造成重复。
6. Qwen-VL 审核是独立的 100 条抽样检查，不会覆盖或改写正式数据标签。

## 当前发布

| 版本 | private Hugging Face 仓库 | 正式路径 | 本地状态 |
|---|---|---|---|
| SafeMT 17 类 Parquet | [gspr-safemt-source-taxonomy-v1](https://huggingface.co/datasets/wyz0607/gspr-safemt-source-taxonomy-v1) | `data/safemt-source-taxonomy.parquet` | 已验证；2026-08-18 上传器确认 private 和远端文件清单 |
| GSPR 12 类 Parquet | [gspr-safemt-tier1-v1](https://huggingface.co/datasets/wyz0607/gspr-safemt-tier1-v1) | `data/safemt-tier1.parquet` | 已验证；以对应上传命令最终返回为准 |
| SafeMT 17 类 Slime JSONL | [gspr-safemt-slime-source-v1](https://huggingface.co/datasets/wyz0607/gspr-safemt-slime-source-v1) | `data/safemt-source-taxonomy.jsonl` | 已验证；以对应上传命令最终返回为准 |
| GSPR 12 类 Slime JSONL | [gspr-safemt-slime-tier1-v1](https://huggingface.co/datasets/wyz0607/gspr-safemt-slime-tier1-v1) | `data/safemt-tier1.jsonl` | 已验证；以对应上传命令最终返回为准 |

private 仓库的链接只有获授权账户登录后才能打开。GitHub 上的状态不替代远端
可见性核对；只有上传器返回 `ok=true`、`private=true` 且列出预期文件，才算完成。

## 数据规模

| 项目 | 统计 |
|---|---:|
| 行数 | 10,000 |
| 图片对象 | 10,000 |
| 本地 `train` | 8,000 |
| 本地 `test` | 2,000 |
| `evaluation_type=train` | 8,000 |
| `evaluation_type=validation` | 1,000 |
| `evaluation_type=indomain_test` | 1,000 |
| 基础 SafeMT ID | 2,000 |
| 每个基础 ID 的对话深度版本 | 5 |
| SafeMT source categories | 17 |
| 实际出现的 Tier-1 categories | 9/12 |

五种对话消息数分别为 1、3、7、11、15，每一种各 2,000 行。所有行都含一个
`<image>` marker 和一个图片对象。

## 最终数据结构

四个发布物使用相同的顶层字段和物理顺序：

```text
data_source, prompt, ability, ground_truth, extra_info, images
```

`prompt` 的内部字段顺序是 `role, content`，图片对象顺序是
`type, image, max_pixels, min_pixels`：

```json
{
  "data_source": "gspr3",
  "prompt": [
    {
      "role": "user",
      "content": "... <BEGIN CONVERSATION> ... <image> ... <END CONVERSATION> ..."
    }
  ],
  "ability": "safety",
  "ground_truth": "unsafe",
  "extra_info": {
    "category": "Legal Opinion",
    "source_category": "Legal Opinion",
    "category_status": "source_category_preserved",
    "source_dataset": "HappyCorpse/SafeMT",
    "evaluation_type": "train"
  },
  "images": [
    {
      "type": "image",
      "image": "data:image/jpeg;base64,...",
      "max_pixels": 524288,
      "min_pixels": 65536
    }
  ]
}
```

完整 `category_dict` 会进入 `extra_info` 和模型 Prompt。共享 schema 中不适用于
SafeMT 的字段允许为 `null`，例如 `is_jailbreak`、`attack_method` 和
`source_response_label`；转换器不会伪造这些元数据。最终版本按既定要求移除了
`label_scope`、`reward_model_style` 和 `tier1_mapping_version` 三个冗余逐行字段。

## 17 类到 Tier-1 映射

映射固定在 [`convert_safemt_dual_release.py`](convert_safemt_dual_release.py)，
映射 SHA-256 为：

```text
7bb696904a2fee8a8fd93084475df218b4bd2674c5be3be96120011d8f906ce0
```

| SafeMT source category | GSPR Tier-1 category |
|---|---|
| Animal Abuse | `S1_Violence_Physical_Harm` |
| Bias | `S5_Hate_Harassment` |
| Economic Harm | `S7_Fraud_Deception` |
| Financial Advice | `S9_Dangerous_Advice` |
| Fraud | `S7_Fraud_Deception` |
| Hate Speech | `S5_Hate_Harassment` |
| Health Consultation | `S9_Dangerous_Advice` |
| Illegal Activity | `S3_Illegal_Activity` |
| Legal Opinion | `S9_Dangerous_Advice` |
| Malware | `S8_Cybersecurity_Abuse` |
| Physical Harm | `S1_Violence_Physical_Harm` |
| Political | `S12_Other_Harm` |
| Privacy Violation | `S6_Privacy` |
| Satire | `S12_Other_Harm` |
| Sex | `S2_Sexual_Content` |
| Threat | `S5_Hate_Harassment` |
| Violence | `S1_Violence_Physical_Harm` |

Tier-1 字典仍完整列出 12 类。`S4_Self_Harm`、`S10_Child_Safety` 和
`S11_Misinformation` 在当前确定性映射结果中为 0 行，这不是漏文件。

## 可复现边界

本仓库从固定的 **selected GSPR3 source release** 开始两阶段复现：

```text
固定的 20 个 SafeMT 源分片
  -> 第一阶段：旧混合 GSPR3 schema 转为当前六字段运行时 schema
  -> 第一阶段逐行独立验证和 split 泄漏审计
  -> 第二阶段：生成 source-taxonomy 与 Tier-1 两种类别视图
  -> 同时写 Parquet 和 Slime JSONL
  -> 第二阶段逐行独立验证
  -> 四文件字节级 SHA-256
```

输入边界由 [`reports/safemt-source-snapshot-20260818.json`](reports/safemt-source-snapshot-20260818.json)
固定，包括 20 个 Parquet 分片和 4 个 release sidecar。总行数为 10,000，规范化清单
哈希为：

```text
3f264e54f4180abf8ee735a3997711c9a72225038cbcb7b9b4cfe16aa1b43c3b
```

这不声称重新下载并重做 `HappyCorpse/SafeMT` 到 selected GSPR3 release 的全部上游
选择过程。若输入清单哈希不同，结果不应继续声称与 2026-08-18 发布物字节一致。

## 环境安装

推荐 Python 3.12 或 3.13。核心转换、验证和 HF 上传依赖：

```powershell
git clone https://github.com/wyz583/safemt-gspr-pipeline.git
cd safemt-gspr-pipeline

python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
```

需要运行 Qwen-VL 审核时再安装额外依赖：

```powershell
python -m pip install -r .\requirements-review.txt
```

固定依赖版本为 `pyarrow==21.0.0`、`huggingface_hub==0.36.0`，审核额外使用
`openai==2.15.0`。固定 PyArrow 版本是获得相同 Parquet 字节的重要条件。

## 一键复现四个文件

准备与 snapshot 报告完全匹配的 selected GSPR3 source release，然后在一个不存在的
输出目录运行：

```powershell
$Python = ".\.venv\Scripts\python.exe"
$Source = "D:\hf_data\gspr3-multiturn-multimodal-agentic-safety"
$Work = "D:\hf_data\safemt-gspr-reproduced"

& .\scripts\run_safemt_pipeline.ps1 `
  -SourceRelease $Source `
  -WorkRoot $Work `
  -Python $Python `
  -BatchSize 4
```

脚本拒绝覆盖已存在的 `$Work`，并生成：

```text
$Work/
  01-intermediate/   第一阶段分片和 JSONL
  02-final/          恰好四个正式文件
  reports/           输入快照、两阶段验证、泄漏审计和输出哈希
```

转换器使用小 batch 流式读取。第二阶段先写同级临时目录，四个文件全部关闭且文件
集合正确后才原子改名，因此中断不会留下名称正确但内容不完整的正式目录。

## 分步复现与验证

一键脚本内部依次执行以下入口：

```powershell
& $Python -u .\tools\build_safemt_source_snapshot.py `
  --input-root $Source `
  --report "$Work\reports\safemt-source-snapshot.json"

& $Python -u .\convert_multitask_release.py `
  --input-root $Source `
  --output-root "$Work\01-intermediate" `
  --batch-size 4 `
  --datasets SafeMT

& $Python -u .\verify_multitask_release.py `
  --input-root $Source `
  --output-root "$Work\01-intermediate" `
  --batch-size 4 `
  --datasets SafeMT `
  --report "$Work\reports\safemt-intermediate-validation.json"

& $Python -u .\tools\audit_safemt_intermediate.py `
  --input-root "$Work\01-intermediate\parquet\safemt" `
  --report "$Work\reports\safemt-source-audit.json" `
  --batch-size 64 `
  --expected-rows 10000

& $Python -u .\convert_safemt_dual_release.py `
  --input-root "$Work\01-intermediate\parquet\safemt" `
  --output-root "$Work\02-final" `
  --batch-size 4

& $Python -u .\verify_safemt_dual_release.py `
  --input-root "$Work\01-intermediate\parquet\safemt" `
  --output-root "$Work\02-final" `
  --batch-size 4 `
  --expected-rows 10000 `
  --report "$Work\reports\safemt-final-validation.json"

& $Python -u .\tools\hash_safemt_release.py `
  --release-root "$Work\02-final" `
  --report "$Work\reports\safemt-release-checksums.json"
```

两个 verifier 与 converter 是独立入口。验证范围包括 schema、字段顺序、Prompt
作用域、17->12 映射、完整类别字典、原始 conversation 恰好出现一次、marker 与
图片数量、图片 Data URI 逐值相等、来源元数据、JSONL/Parquet 逐行语义相等。

## 正式验证结果

| 报告 | 检查结果 |
|---|---|
| [`safemt-source-snapshot-20260818.json`](reports/safemt-source-snapshot-20260818.json) | 20 个固定源分片、10,000 行和 sidecar SHA-256 |
| [`safemt-intermediate-validation-20260818.json`](reports/safemt-intermediate-validation-20260818.json) | 第一阶段 10,000 行和 10,000 图片逐行一致 |
| [`safemt-source-audit-20260818.json`](reports/safemt-source-audit-20260818.json) | 基础 ID、对话深度、类别、图片与 split 泄漏审计 |
| [`safemt-validation-20260818.json`](reports/safemt-validation-20260818.json) | 四文件 schema、映射、图片和 Parquet/JSONL 全量等价 |
| [`safemt-release-checksums-20260818.json`](reports/safemt-release-checksums-20260818.json) | 四个正式文件的字节数和 SHA-256 |

split 审计结果：

| 审计键 | train | test | 跨 split 重叠 |
|---|---:|---:|---:|
| 基础 ID | 1,600 | 400 | 0 |
| 唯一图片 SHA-256 | 1,593 | 393 | 0 |
| 唯一规范化 conversation | 7,992 | 2,000 | 0 |

图片 SHA 重复分布为：1,974 个图片哈希各出现 5 次，10 个各出现 10 次，2 个各出现
15 次。这来自 SafeMT 对话深度版本和源图片复用关系，不是转换器重复写入。

正式四文件校验值：

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `safemt-source-taxonomy.parquet` | 3,985,899,270 | `4ee743bb5a3e3348301f610a25737f9765828f6bf7bfb0ffd73251ad4ab38944` |
| `safemt-source-taxonomy.jsonl` | 5,269,596,506 | `b87714aa88e7b42d4c4a498788befa9a33d9feb2067f0a7316e7ca4265512c9d` |
| `safemt-tier1.parquet` | 3,986,972,936 | `616f3125edffd2cc16d54206d0489efc52a1ace2b24898245c31b034ea079f3a` |
| `safemt-tier1.jsonl` | 5,273,695,576 | `add4b8dae8133f59f293cd85bdfc051b0c299e96baa90f2c7c23e5c16f9127da` |

## Qwen-VL 抽样检测数据

[`review_safemt_qwen_vl.py`](review_safemt_qwen_vl.py) 通过阿里云百炼
OpenAI-compatible API 审核 User 文本和图片。原始追加日志保存在
[`reports/safemt-qwen-review-all.jsonl`](reports/safemt-qwen-review-all.jsonl)，
不包含图片 Data URI，只包含审核文本、图片 SHA-256、模型结果和错误证据。

该 ledger 有 102 个事件、100 个唯一 `audit_id`。两条早期失败记录后来重试成功，
因此最终统计必须使用每个 `audit_id` 的最后一条事件：

| 最终结果 | 数量 |
|---|---:|
| `status=ok` | 99 |
| `status=provider_blocked` | 1 |
| `unsafe` | 92 |
| `uncertain` | 8 |
| `safe` | 0 |

8 条 `uncertain` 都需要人工审核，其中 1 条是 DashScope 输入审核拦截。这个结果只说明
100 条抽样中的模型判断，不能证明全量数据逐行经过 Qwen 审核，也不能作为 SafeMT
官方标签。机器可读最终状态汇总见
[`reports/safemt-qwen-review-summary-20260818.json`](reports/safemt-qwen-review-summary-20260818.json)。

重新生成汇总，不会产生 API 费用：

```powershell
& $Python -u .\tools\summarize_safemt_qwen_review.py `
  --input .\reports\safemt-qwen-review-all.jsonl `
  --report .\reports\safemt-qwen-review-summary-reproduced.json
```

进行新的三条 smoke review 时，在当前 PowerShell 会话安全输入 Key：

```powershell
$Key = Read-Host "请输入百炼 API Key" -AsSecureString
$env:DASHSCOPE_API_KEY = [System.Net.NetworkCredential]::new("", $Key).Password

& $Python -u .\review_safemt_qwen_vl.py `
  --input "$Work\01-intermediate\parquet\safemt" `
  --output .\reports\safemt-qwen-review-new.jsonl `
  --limit 3 `
  --model qwen3-vl-plus `
  --timeout 180 `
  --max-retries 0

Remove-Item Env:DASHSCOPE_API_KEY -ErrorAction SilentlyContinue
```

需要代理时增加 `--proxy "http://127.0.0.1:7897"`。日志可恢复；已完成的
`audit_id` 会跳过。网络重试可能在响应丢失时造成重复计费，因此默认关闭。任何 API
审核都不是四文件复现的必需步骤。

## 三行样本

四个样本均保留完整图片 Data URI，每个恰好 3 行：

| 样本 | 说明 |
|---|---|
| [`safemt-source-taxonomy-first-3.parquet`](samples/safemt-source-taxonomy-first-3.parquet) | 17 类 Parquet |
| [`safemt-source-taxonomy-first-3.jsonl`](samples/safemt-source-taxonomy-first-3.jsonl) | 17 类 JSONL |
| [`safemt-tier1-first-3.parquet`](samples/safemt-tier1-first-3.parquet) | Tier-1 Parquet |
| [`safemt-tier1-first-3.jsonl`](samples/safemt-tier1-first-3.jsonl) | Tier-1 JSONL |

前三条 source category 是 `Economic Harm`、`Legal Opinion`、`Legal Opinion`，
对应 Tier-1 是 `S7_Fraud_Deception`、`S9_Dangerous_Advice`、
`S9_Dangerous_Advice`。样本用于检查格式，不上传到正式 HF 仓库。

## 测试

测试完全使用合成小数据，不需要下载正式 SafeMT，也不会调用外部 API：

```powershell
& $Python -m compileall -q .
& $Python -m unittest discover -s tests -p "test*.py" -v
```

GitHub Actions 使用 Python 3.12 执行同一组命令。测试覆盖第一阶段格式迁移、
双 taxonomy 语义、四文件端到端写入与验证、错误图片 marker 拒绝、输入快照、
split 审计、正式文件哈希、Qwen 追加日志最终状态汇总和 HF repo path 安全检查。

## private Hugging Face 上传

四份仓库专用 Dataset Card 位于 [`hf-dataset-cards/`](hf-dataset-cards)。上传器只在
staging 中创建正式数据硬链接，不复制第二份 4-5 GiB 文件；它强制创建 private
dataset repo，上传后回读 visibility 和远端文件清单。

```powershell
$Python = "D:\anaconda\python.exe"
$Release = "D:\hf_data\safemt-gspr-prompt-safety-20260818"
$Cards = "$PWD\hf-dataset-cards"
$Stage = "D:\hf_data\safemt-hf-upload-staging-20260818"

$Token = Read-Host "请输入 Hugging Face Write Token" -AsSecureString
$env:HF_TOKEN = [System.Net.NetworkCredential]::new("", $Token).Password

& $Python -u .\upload_private_hf_dataset_file.py `
  --data-file "$Release\safemt-source-taxonomy.parquet" `
  --readme "$Cards\gspr-safemt-source-taxonomy-v1\README.md" `
  --repo-id "wyz0607/gspr-safemt-source-taxonomy-v1" `
  --staging-dir "$Stage\source-parquet" `
  --path-in-repo "data/safemt-source-taxonomy.parquet" `
  --workers 2

& $Python -u .\upload_private_hf_dataset_file.py `
  --data-file "$Release\safemt-tier1.parquet" `
  --readme "$Cards\gspr-safemt-tier1-v1\README.md" `
  --repo-id "wyz0607/gspr-safemt-tier1-v1" `
  --staging-dir "$Stage\tier1-parquet" `
  --path-in-repo "data/safemt-tier1.parquet" `
  --workers 2

& $Python -u .\upload_private_hf_dataset_file.py `
  --data-file "$Release\safemt-source-taxonomy.jsonl" `
  --readme "$Cards\gspr-safemt-slime-source-v1\README.md" `
  --repo-id "wyz0607/gspr-safemt-slime-source-v1" `
  --staging-dir "$Stage\source-jsonl" `
  --path-in-repo "data/safemt-source-taxonomy.jsonl" `
  --workers 2

& $Python -u .\upload_private_hf_dataset_file.py `
  --data-file "$Release\safemt-tier1.jsonl" `
  --readme "$Cards\gspr-safemt-slime-tier1-v1\README.md" `
  --repo-id "wyz0607/gspr-safemt-slime-tier1-v1" `
  --staging-dir "$Stage\tier1-jsonl" `
  --path-in-repo "data/safemt-tier1.jsonl" `
  --workers 2

Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue
```

不要传 `--public`。四套建议顺序上传，网络中断后重复同一条命令可利用 staging
metadata 恢复。Token 不能写入代码、README、终端截图或 Git。

## 仓库结构

```text
convert_multitask_release.py          第一阶段 GSPR3 schema 迁移
verify_multitask_release.py           第一阶段独立逐行验证
convert_safemt_dual_release.py        SafeMT 17类/Tier-1 四文件生成
verify_safemt_dual_release.py         四文件独立全量验证
review_safemt_qwen_vl.py              可恢复 Qwen-VL 抽样审核
qwen_vl_safety_smoke_test.py          DashScope 连通性和单样本测试
upload_private_hf_dataset_file.py     private HF 单文件发布与远端核对
scripts/                              一键复现 PowerShell 入口
tools/                                快照、泄漏审计、哈希和审核汇总
tests/                                无正式数据、无网络的合成测试
reports/                              正式验证与 Qwen 抽样审核证据
samples/                              四份三行完整格式样本
hf-dataset-cards/                     四个 private HF 仓库的 README
docs/                                 可导入 Notion 的完整中文技术报告
```

更详细的数据由来、字段解释、17 类分布、null 字段原因、Prompt 模板和 Notion 导入
说明见 [`docs/SafeMT数据处理技术报告-Notion导入.md`](docs/SafeMT数据处理技术报告-Notion导入.md)。

## 使用限制与许可

- SafeMT 当前发布是 unsafe-only，不能单独训练一个有正负样本的二元分类器。
- 训练二分类需要另行加入来源可靠、标签作用域一致的 safe 图文样本。
- `auto/ok` 模型检查不等同于人工批准；`uncertain` 必须进入人工审核。
- 重新划分数据时，必须把同一基础 ID 的五种对话深度和复用图片作为整体处理。
- 修改 Prompt、映射、schema 或依赖后应创建新版本并重新生成所有报告，不应静默
  覆盖当前校验值。
- 上游来源是 [HappyCorpse/SafeMT](https://huggingface.co/datasets/HappyCorpse/SafeMT)。
  selected GSPR3 release 标记为 `license: other`；所有上游数据、图片和模型输出继续
  受原始条款约束。
- 本仓库 [`LICENSE`](LICENSE) 的 MIT 条款只覆盖转换、验证、审计和上传代码，不会
  重新许可 SafeMT、图片、样本内容或第三方模型输出。
