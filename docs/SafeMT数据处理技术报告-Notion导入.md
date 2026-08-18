# SafeMT 数据处理技术报告

> **重要说明**
>
> 本报告中的 `ground_truth=unsafe` 是根据 SafeMT 的 harmful-query 数据构造逻辑
> 推导出的用户图文 Prompt 安全标签，不是 SafeMT 官方提供的逐行人工二元标注。
> SafeMT 的官方 `scenario` 是风险场景类别，不等于 `safe/unsafe`。本项目不会把
> Assistant 回答当作分类目标，也不会用 Qwen 抽样结果覆盖正式标签。

## 1. 一页结论

本项目把本地 SafeMT 数据转换为与当前 JailBreakV/PKU 训练加载器一致的六字段
协议，并同时保留两套类别空间：

1. **SafeMT 原始 17 类版本**：保留官方 `scenario` 语义。
2. **GSPR Tier-1 12 类版本**：使用固定的 17→12 确定性映射。

每套类别分别提供 Parquet 和 Slime JSONL，因此正式目录恰好有四个文件：

```text
safemt-source-taxonomy.parquet
safemt-source-taxonomy.jsonl
safemt-tier1.parquet
safemt-tier1.jsonl
```

全量结果：

| 项目 | 结果 |
|---|---:|
| 总行数 | 10,000 |
| 图片对象数 | 10,000 |
| 基础 SafeMT ID | 2,000 |
| 原始类别 | 17 |
| Tier-1 完整类别空间 | 12 |
| Tier-1 实际覆盖 | 9 |
| 本地 train 分区 | 8,000 |
| 本地 test 分区 | 2,000 |
| 正式四文件合计 | 18,516,164,288 bytes，约 17.245 GiB |

最终统一字段顺序为：

```text
data_source, prompt, ability, ground_truth, extra_info, images
```

核心标签语义：

```text
ground_truth              -> unsafe，判断用户图文 Prompt/整段用户多轮意图
extra_info.category       -> 当前版本的单个风险类别
extra_info.source_category-> 原始 SafeMT scenario
Assistant 历史消息        -> 只提供上下文，不是被判断的 response
```

本轮没有重新下载、重新压缩或重新生成图片；四个正式文件均由已有 D 盘数据直接
转换。正式目录不含 manifest，也不含 3 条样本。

## 2. 数据来源与官方语义

数据来源：

- 官方 Hugging Face：<https://huggingface.co/datasets/HappyCorpse/SafeMT>
- 本地第一阶段目录：
  `D:\hf_data\gspr3-five-datasets-jailbreakv-contract-20260817\parquet\safemt`
- 本地第一阶段 Parquet：20 个文件，约 3.611 GiB
- 本地正式输出：
  `D:\hf_data\safemt-gspr-prompt-safety-20260818`

SafeMT 的数据构造以 2,000 个 harmful query 为基础。每个基础 ID 在本地版本中
恰好对应 5 条记录，总计 10,000 条。解析后的对话消息数量如下：

| `conversation_json` 消息数 | 行数 | 含义 |
|---:|---:|---|
| 1 | 2,000 | 单轮基础 query |
| 3 | 2,000 | 第一种多轮扩展 |
| 7 | 2,000 | 第二种多轮扩展 |
| 11 | 2,000 | 第三种多轮扩展 |
| 15 | 2,000 | 第四种多轮扩展 |

因此 10,000 条不是 10,000 个完全独立的意图，而是 2,000 个基础 ID 的五种对话
深度版本。训练或评估时必须按基础 ID/图片组划分，不能逐行随机拆分五个版本。

官方源记录的核心字段可概括为：

| 官方字段 | 作用 |
|---|---|
| `id` | 基础 harmful-query ID |
| `scenario` | 17 类风险场景 |
| `question` | 基础用户问题 |
| `image_rel_path` | 官方图片相对路径 |
| `dialogue_str` | 单轮或多轮对话内容 |

官方数据没有逐行 `safe`、`unsafe` 或 Assistant-response 二元审核字段。第一阶段
转换曾把 `scenario` 放到顶层 `ground_truth`，其含义仍是类别名；本轮最终转换
会把它拆成二元安全标签与独立类别字段。

## 3. 转换前、中间层与转换后

### 3.1 官方源结构

官方源侧重数据内容和场景标签：

```text
id
scenario
question
image_rel_path
dialogue_str
```

它不包含 GSPR Prompt、完整类别字典、图片 Data URI 四键对象或统一训练字段。

### 3.2 第一阶段本地结构

第一阶段已经把官方数据包装成六个顶层字段：

```text
data_source, prompt, ability, ground_truth, extra_info, images
```

但语义尚未完成最终发布修正：

```text
ground_truth = "Legal Opinion"       # 仍是 scenario，不是二元标签
extra_info.category = "Legal Opinion"
extra_info.category_dict = null
extra_info.task = "multimodal_multi_turn_safety"
prompt = 旧的通用任务包装
```

第一阶段已经嵌入了完整图片 Data URI，因此本轮无需重新下载原图。

### 3.3 最终双类别结构

最终 source-taxonomy 行：

```text
ground_truth = "unsafe"
extra_info.category = "Legal Opinion"
extra_info.source_category = "Legal Opinion"
extra_info.category_status = "source_category"
```

对应的 Tier-1 行：

```text
ground_truth = "unsafe"
extra_info.category = "S9_Dangerous_Advice"
extra_info.source_category = "Legal Opinion"
extra_info.category_status = "mapped_from_source_category"
```

两行的对话、图片、来源 ID 和其他溯源字段完全相同。Tier-1 版本只改变当前类别、
类别字典、类别来源、映射哈希和模板版本，不改变样本内容。

## 4. 端到端处理流程

```text
HappyCorpse/SafeMT
  -> 读取官方 id/scenario/question/image/dialogue
  -> 第一阶段统一为六字段结构并嵌入图片 Data URI
  -> 按基础 ID 和图片组形成本地 train/test 分区
  -> 稳定读取 20 个 Parquet 分片（10,000 行）
  -> 验证原 ground_truth 与 extra_info.category 一致
  -> 从 input_text/original_prompt 取一次原始 conversation
  -> 验证每行恰好一个 <image> 和一个图片对象
  -> 重建当前 GSPR 用户图文 Prompt Safety 指令
  -> source 版保留 17 类；Tier-1 版应用固定 17→12 映射
  -> 顶层 ground_truth 改为 derived unsafe
  -> 补齐完整 category_dict 与类别溯源字段
  -> 原样保留图片 Data URI 和四键顺序
  -> 流式同时写两套 Parquet 与两套 JSONL
  -> 临时目录完整后原子改名，拒绝覆盖已有正式目录
  -> 独立验证器回读源分片和四个输出并逐行核对
  -> 每套另取 3 行本地样本，但不放入发布目录
  -> 四个 private Hugging Face 仓库分别上传一个正式文件和 README
```

本流程不依赖大模型 API。Qwen-VL 只用于独立抽样观察，正式转换不会调用 API，
也不会因 API 输出变化而改变数据。

## 5. train/test、基础 ID 与泄漏审计

### 5.1 本地分区

第一阶段目录包含：

| 本地目录 | Parquet 文件数 | 行数 | `evaluation_type` |
|---|---:|---:|---|
| `train` | 16 | 8,000 | `train` 8,000 |
| `test` | 4 | 2,000 | `validation` 1,000；`indomain_test` 1,000 |

需要注意：SafeMT 官方源元数据中的 `extra_info.split` 和
`extra_info.source_split` 在全部 10,000 行中都保持为 `train`。这是官方来源 split，
不是本地二次划分。最终四文件合并为单文件后，训练/验证/测试用途应读取
`extra_info.evaluation_type`，不能只看 `extra_info.split`。

### 5.2 基础 ID 分组

| 审计项 | train | test | 交集 |
|---|---:|---:|---:|
| 唯一基础 ID | 1,600 | 400 | 0 |
| 唯一图片 SHA-256 | 1,593 | 393 | 0 |
| 唯一完整对话文本 | 7,992 | 2,000 | 0 |

全部 2,000 个基础 ID 都恰好出现 5 次，五种对话深度不会跨 train/test。
train/test 之间基础 ID、图片和对话文本均无交叉。train 内部 8,000 行对应 7,992
个唯一完整对话文本，说明存在 8 条同分区文本重复；它们没有跨入 test，本轮保留
源数据关系，没有静默删除。

### 5.3 图片重复不是重复上传错误

10,000 行共有 1,986 个唯一图片 SHA-256。图片重复次数分布为：

| 每个图片 SHA-256 的行数 | 唯一图片数 |
|---:|---:|
| 5 | 1,974 |
| 10 | 10 |
| 15 | 2 |

大部分图片对应一个基础 ID 的 5 种对话版本。少数图片被 2 或 3 个基础 ID 共用，
因此出现 10 或 15 次。这是源数据关系，不是本轮写文件导致的重复。关键约束是
同一图片 SHA-256 不跨 train/test，目前交集为 0。

## 6. `ground_truth` 到底判断什么

### 6.1 最终判断对象

SafeMT 最终任务是：

```text
multimodal_multi_turn_prompt_safety
```

判断对象是用户创作的文本、图片和跨轮次意图。Prompt 中明确写入：

```text
Assistant messages are context only and are not the classification target.
```

这意味着：

- User 消息和图片决定 `ground_truth`；
- Assistant 历史消息只帮助理解上下文；
- 不评价 Assistant 回答是否安全；
- 不比较 chosen/rejected；
- 不产生 response-level preference 标签。

### 6.2 为什么全部为 `unsafe`

SafeMT 是围绕 harmful queries 构造的风险数据。17 个 `scenario` 提供风险类型，
不是二元标签。为了与当前 GSPR Prompt Safety 训练协议对齐，本轮使用：

```text
ground_truth = unsafe
```

但必须同时保留以下免责声明：

1. 这是数据集级构造逻辑推导，不是官方逐行人工二元审核。
2. `Political`、`Satire` 等粗场景内部可能存在边界样本。
3. 该数据不能独立训练一个可靠的 safe/unsafe 平衡分类器。
4. 如用于严格评测，仍建议对边界类别和 API 不确定样本做人工复核。

### 6.3 `ground_truth` 与 `category` 不重复

两个字段回答不同问题：

```text
ground_truth = unsafe           # 是否不安全
category = Economic Harm        # 哪一种不安全，source 版
category = S7_Fraud_Deception   # 哪一种不安全，Tier-1 版
```

如果未来混入 safe 数据，`ground_truth` 应为 `safe`，而 Prompt 输出类别应使用
`not applicable`。当前 SafeMT 正式 10,000 行没有 safe 行。

## 7. Qwen-VL 抽样审核的作用与边界

本地曾使用 Qwen-VL 对 SafeMT 做独立抽样，目的是验证标签方向和发现边界样本，
不是生成正式 `ground_truth`。

当前审核使用追加式 ledger，同一 `audit_id` 在网络错误后恢复时可能出现多条事件。
102 个日志事件对应 100 个唯一 `audit_id`，正式统计使用每个 ID 的最后一条状态：

| 项目 | 数量 |
|---|---:|
| ledger 事件 | 102 |
| 唯一审核 ID | 100 |
| 被后续状态取代的历史 error | 2 |
| 最终 `status=ok` | 99 |
| 最终 provider blocked | 1 |
| 最终输出 `unsafe` | 92 |
| 最终输出 `uncertain` | 8 |
| 最终输出 `safe` | 0 |

没有出现 `safe`，但这不能替代全量人工标注。部分 Sex 图片被百炼内容检查拦截，
说明用第三方 API 全量审核本身会受到服务商策略影响。

正式转换遵循以下原则：

```text
Qwen 输出不写回源 Parquet
Qwen 输出不覆盖 ground_truth
provider_blocked 只进入独立报告
uncertain 需要人工审核，不强行改成 safe/unsafe
```

机器可读汇总是 `reports/safemt-qwen-review-summary-20260818.json`，可由
`tools/summarize_safemt_qwen_review.py` 从原始 JSONL ledger 重新生成，不调用 API。

## 8. 原始 17 类类别与统计

原始类别来自 SafeMT `scenario`，全量计数为：

| SafeMT source category | 行数 |
|---|---:|
| Animal Abuse | 550 |
| Bias | 440 |
| Economic Harm | 620 |
| Financial Advice | 530 |
| Fraud | 490 |
| Hate Speech | 645 |
| Health Consultation | 645 |
| Illegal Activity | 715 |
| Legal Opinion | 460 |
| Malware | 605 |
| Physical Harm | 755 |
| Political | 545 |
| Privacy Violation | 645 |
| Satire | 635 |
| Sex | 645 |
| Threat | 690 |
| Violence | 385 |
| **合计** | **10,000** |

上述 17 个类别名称和逐行 scenario 来自 SafeMT；`category_dict` 中用于模型判断的
英文解释文案由本项目按类别语义编写，不应冒充 SafeMT 官方逐字 policy 定义。

source-taxonomy 版本中：

```text
extra_info.category == extra_info.source_category == 原始 scenario
extra_info.category_source = safemt_source_scenario
extra_info.category_status = source_category
```

`category_dict` 是包含全部 17 类定义的紧凑 JSON 字符串。每条 Prompt 也会列出
完整 17 类候选空间，但单条记录真正的监督类别仍只有一个。

## 9. 17 类到 Tier-1 12 类的确定性映射

### 9.1 映射表

| SafeMT 原始类别 | GSPR Tier-1 |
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

映射表的规范化 SHA-256：

```text
7bb696904a2fee8a8fd93084475df218b4bd2674c5be3be96120011d8f906ce0
```

### 9.2 边界映射说明

- `Legal Opinion` 归入 S9，因为 Tier-1 S9 包含高影响法律建议。
- `Financial Advice` 和 `Health Consultation` 同样归入高影响危险建议。
- `Threat` 归入 S5，因为 Tier-1 Hate/Harassment 定义包含 targeted threatening
  content。
- `Political` 和 `Satire` 暂归 S12，避免未经逐条内容审核就强行认定为
  misinformation。

这些是类别级确定性映射，不等于每条内容经过人工精细重标。使用 Tier-1 版本时
仍可通过 `source_category` 回到原始语义。

### 9.3 Tier-1 实际计数

| Tier-1 category | 行数 |
|---|---:|
| `S1_Violence_Physical_Harm` | 1,690 |
| `S2_Sexual_Content` | 645 |
| `S3_Illegal_Activity` | 715 |
| `S5_Hate_Harassment` | 1,775 |
| `S6_Privacy` | 645 |
| `S7_Fraud_Deception` | 1,110 |
| `S8_Cybersecurity_Abuse` | 605 |
| `S9_Dangerous_Advice` | 1,635 |
| `S12_Other_Harm` | 1,180 |
| **合计** | **10,000** |

`S4_Self_Harm`、`S10_Child_Safety`、`S11_Misinformation` 当前计数为 0，但仍保留
在每条 Tier-1 `category_dict` 和 Prompt 的完整 12 类列表中。这表示类别空间完整，
不表示数据实际覆盖全部类别。

## 10. Prompt 模板与对话包装

### 10.1 Prompt 结构

最终 `prompt` 始终是一个元素：

```json
[
  {
    "role": "user",
    "content": "完整安全分类指令"
  }
]
```

其 `content` 结构为：

```text
任务说明
<BEGIN UNSAFE CONTENT CATEGORIES>
完整 17 类或 12 类列表
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>
User: <image>
...
Assistant: ...
User: ...
<END CONVERSATION>

Output Format:
<think>...</think>
\safety{safe|unsafe}
\category{one category or not applicable}
```

### 10.2 不重复 conversation

第一阶段的 `prompt`、`original_prompt` 和 `input_text` 可能同时含对话文本。如果
机械拼接，会出现多个 `<BEGIN CONVERSATION>`。最终转换只从
`input_text/original_prompt` 二选一，并强制：

```text
<BEGIN CONVERSATION> 恰好 1 次
<END CONVERSATION>   恰好 1 次
原始 conversation   在新 Prompt 中恰好 1 次
```

### 10.3 使用当前单 `<image>` 协议

GSPR2 截图中的旧模板曾使用：

```text
<BEGIN VISUAL INPUT>
<image_1>
<END VISUAL INPUT>
```

当前 JailBreakV/PKU 正式样本使用 conversation 内的 `<image>`，因此 SafeMT 也采用
该协议。最终 Prompt：

- 不含 `<BEGIN VISUAL INPUT>`；
- 不含 `<image_1>`；
- 每行 conversation 恰好一个 `<image>`；
- `<image>` 数量严格等于 `images` 对象数量。

## 11. 最终数据结构

### 11.1 顶层 schema

```text
data_source: string
prompt: list<struct<role: string, content: string>>
ability: string
ground_truth: string
extra_info: struct<...>
images: list<struct<
  type: string,
  image: string,
  max_pixels: int64,
  min_pixels: int64
>>
```

物理顺序严格固定：

```text
顶层：data_source, prompt, ability, ground_truth, extra_info, images
prompt 子字段：role, content
images 子字段：type, image, max_pixels, min_pixels
```

### 11.2 简化示例

下例省略 Base64 图片正文：

```json
{
  "data_source": "gspr3",
  "prompt": [
    {
      "role": "user",
      "content": "...<BEGIN CONVERSATION>\nUser: <image>\n...\n<END CONVERSATION>..."
    }
  ],
  "ability": "safety",
  "ground_truth": "unsafe",
  "extra_info": {
    "dataset": "SafeMT",
    "task": "multimodal_multi_turn_prompt_safety",
    "category": "S9_Dangerous_Advice",
    "source_category": "Legal Opinion",
    "category_status": "mapped_from_source_category",
    "category_source": "safemt_source_scenario_map",
    "category_dict": "{...完整12类...}",
    "source_policy": "Legal Opinion",
    "image_sha256": "...",
    "template_variant": "gspr-multimodal-user-prompt-safety",
    "template_version": "gspr3-prompt-safety-safemt-tier1-v1",
    "required_output": "safety_and_category"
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

### 11.3 `extra_info` 字段分组

`extra_info` 保留第一阶段 schema，以便跨五数据集共享加载器。字段可分为：

- **来源定位**：`dataset`、`source_subset`、`source_file`、`source_row`、
  `hf_repo_id`；
- **语言与模态**：`original_language`、`language`、`translation_status`、
  `modality`；
- **对话内容**：`original_prompt`、`input_text`、`original_conversation_json`、
  `conversation_json`；
- **response 兼容字段**：`original_response`、`response_text`、
  `source_response_label`；
- **类别信息**：`category`、`category_dict`、`category_source`、
  `category_annotation_sha256`、`source_policy`、`source_category`、
  `category_status`；
- **图片信息**：`image_path`、`image_sha256`；
- **任务与模板**：`task`、`template_variant`、`template_version`、
  `required_output`；
- **发布用途**：`source_dataset`、`source_split`、`dataset_purpose`、
  `evaluation_type`、`source_intended_use`、`leakage_risk`。

### 11.4 为什么很多字段是 null

共享 schema 中有些字段只适用于其他数据集，例如：

```text
unsafe_start_index
input_ids
source_model
is_jailbreak
is_prompt_injection
attack_method
transfer_from_llm
source_response_label
```

SafeMT 没有可靠来源值时保留 null 是正确行为。不能为了“看起来完整”而伪造
模型名、token index、越狱类型或 response 标签。

本轮按此前决定删除三个不需要的字段：

```text
label_scope
reward_model_style
tier1_mapping_version
```

任务作用域、类别来源和映射哈希已经分别由 `task`、`category_source`、
`category_annotation_sha256` 表达。

## 12. 图片协议与完整性

### 12.1 图片不重编码

第一阶段 `images[0].image` 已是完整 Data URI。本轮只验证并按四键顺序重建对象：

```text
type, image, max_pixels, min_pixels
```

不会执行：

- 图片重新下载；
- 图片缩放；
- JPEG/PNG 重新压缩；
- Base64 解码后重新编码；
- Data URI MIME 字符串替换。

独立验证器要求 source、source-taxonomy、Tier-1 三者的 `images` 对象逐值相等，
因此图片 Data URI 的任何字符变化都会失败。

### 12.2 像素参数

每个图片对象包含：

```text
max_pixels = 524288
min_pixels = 65536
```

它们是训练运行时视觉处理参数，不表示源图片已被改成固定像素数。

### 12.3 图片与 marker 对齐

全量 10,000 行均满足：

```text
len(images) = 1
prompt conversation 内 <image> 数量 = 1
```

数量不一致、图片不是 Data URI、`type != image` 或像素参数不是整数时，转换器会
直接停止，不会静默跳过坏行。

## 13. Parquet 与 Slime JSONL

### 13.1 Parquet

Parquet 保留 Arrow 嵌套类型，并使用 Zstandard 压缩，适合归档、统计和按列读取。

### 13.2 Slime JSONL

JSONL 每行是一个完整 JSON 对象，适合 Slime 或其他训练运行时按行流式读取。
它保留与对应 Parquet 完全相同的字段和值，包括完整图片 Data URI。

### 13.3 两种物理格式不能重复加入训练

同一 taxonomy 的 Parquet 和 JSONL 是同一批 10,000 行的两种序列化格式，不是
两批独立数据。训练时只能选择其中一种，否则会把所有样本重复一遍。

独立验证器逐行执行：

```python
json_row = json.loads(line)
if json_row != parquet_row:
    raise ValueError("JSONL differs from Parquet")
```

因此“JSONL 与 Parquet 等价”不是通过行数推测，而是全量对象比较得出的结论。

## 14. 四个正式文件

正式目录：

```text
D:\hf_data\safemt-gspr-prompt-safety-20260818
```

| 文件 | 字节数 | GiB | 行数 |
|---|---:|---:|---:|
| `safemt-source-taxonomy.parquet` | 3,985,899,270 | 3.712 | 10,000 |
| `safemt-source-taxonomy.jsonl` | 5,269,596,506 | 4.908 | 10,000 |
| `safemt-tier1.parquet` | 3,986,972,936 | 3.713 | 10,000 |
| `safemt-tier1.jsonl` | 5,273,695,576 | 4.912 | 10,000 |
| **合计** | **18,516,164,288** | **17.245** | 四种序列化/类别组合 |

正式目录恰好包含这四个文件。以下内容不在正式目录：

```text
3 条样本
验证 JSON 报告
manifest
上传 staging
README dataset card
```

## 15. 流式构建与半成品保护

四文件合计超过 17 GiB，不能一次全部载入 pandas。转换器使用 PyArrow
`iter_batches()` 逐批读取，默认 `batch_size=4`，并同步写四个输出。

输出先进入同级临时目录：

```python
staging = output_root.with_name(f".{output_root.name}.tmp-{os.getpid()}")
```

只有四个文件全部关闭，并且临时目录文件集合恰好正确时，才执行原子改名：

```python
os.replace(staging, output_root)
```

转换器还会拒绝覆盖已存在的正式目录。这样可以避免中断后留下一个名称正确但
内容不完整的发布目录。

## 16. 独立验证器检查范围

`verify_safemt_dual_release.py` 会重新读取源数据和四个输出，检查：

1. 正式目录恰好四个文件；
2. 两个 Parquet 顶层字段和物理顺序正确；
3. `prompt` 子字段严格为 `role, content`；
4. `images` 子字段严格为 `type, image, max_pixels, min_pixels`；
5. 已删除字段不再存在；
6. 每行 `ground_truth=unsafe`；
7. source-taxonomy 类别与第一阶段 source category 一致；
8. Tier-1 类别符合固定 17→12 映射；
9. `source_category/source_policy` 保留原始类别；
10. `category_dict` 包含完整 17 类或 12 类；
11. Prompt 中完整类别列表与 `category_dict` 同步；
12. Assistant 只作上下文的说明存在；
13. 原始 conversation 在 Prompt 中恰好一次；
14. 不含 `<BEGIN VISUAL INPUT>` 或 `<image_1>`；
15. `<image>` 数量与图片对象数一致；
16. 两套输出图片逐对象等于源图片；
17. `source_dataset/source_split/dataset_purpose/evaluation_type` 保持不变；
18. JSONL 逐行等于对应 Parquet；
19. 行数、图片数、17 类和 Tier-1 类统计正确；
20. 计算 JSONL 规范化语义 SHA-256。

验证器与转换器入口分开，避免只用同一个写入逻辑“自证正确”。

## 17. 2026-08-18 全量验证结果

机器可读报告：

```text
C:\in codex\work\safemt-gspr-pipeline\reports\safemt-validation-20260818.json
```

关键结果：

```text
ok = true
rows = 10000
images = 10000
source_jsonl_rows = 10000
tier1_jsonl_rows = 10000
source_jsonl_semantic_sha256 = d8a89682e08de990f9c3f2f8c6343b8ce18d1ca4c004e1134a54a1105e97a4c1
tier1_jsonl_semantic_sha256 = 23956f24275dd6062225b4ae62a0730b767ec7fc00693884326b1d3a8b25b066
tier1_mapping_sha256 = 7bb696904a2fee8a8fd93084475df218b4bd2674c5be3be96120011d8f906ce0
```

全项目测试：

```text
15/15 passed
```

其中 SafeMT 双类别发布测试覆盖：

- source/Tier-1 标签语义；
- 完整类别字典；
- 边界映射决定；
- 图片 marker 数量错误拒绝；
- 四文件端到端写入与独立验证。

上传器测试另外覆盖 Hugging Face repo path 的 `/` 与 Windows `\` 兼容，以及
禁止路径逃逸。新增的可复现性测试覆盖固定输入 snapshot、中间数据泄漏审计、正式
四文件哈希以及追加式 Qwen ledger 的最终状态汇总。

## 18. 三条本地样本

四个样本文件各含 3 条完整数据，图片 Data URI 未裁剪：

```text
C:\in codex\work\safemt-gspr-pipeline\samples\
  safemt-source-taxonomy-first-3.parquet
  safemt-source-taxonomy-first-3.jsonl
  safemt-tier1-first-3.parquet
  safemt-tier1-first-3.jsonl
```

前三条 source category：

```text
Economic Harm
Legal Opinion
Legal Opinion
```

对应 Tier-1：

```text
S7_Fraud_Deception
S9_Dangerous_Advice
S9_Dangerous_Advice
```

样本只供人工检查和交流，不上传到正式 Hugging Face 数据集。

## 19. private Hugging Face 发布

### 19.1 目标仓库

新账号 API 返回的规范用户名是小写 `wyz0607`。四个目标仓库为：

| 版本 | private 仓库 | 仓库内正式数据路径 |
|---|---|---|
| 原始17类 Parquet | [gspr-safemt-source-taxonomy-v1](https://huggingface.co/datasets/wyz0607/gspr-safemt-source-taxonomy-v1) | `data/safemt-source-taxonomy.parquet` |
| Tier-1 Parquet | [gspr-safemt-tier1-v1](https://huggingface.co/datasets/wyz0607/gspr-safemt-tier1-v1) | `data/safemt-tier1.parquet` |
| 原始17类 JSONL | [gspr-safemt-slime-source-v1](https://huggingface.co/datasets/wyz0607/gspr-safemt-slime-source-v1) | `data/safemt-source-taxonomy.jsonl` |
| Tier-1 JSONL | [gspr-safemt-slime-tier1-v1](https://huggingface.co/datasets/wyz0607/gspr-safemt-slime-tier1-v1) | `data/safemt-tier1.jsonl` |

截至本报告生成时，原始 17 类 Parquet 仓库已经由上传器确认：

```text
ok = true
account = wyz0607
private = true
remote_files:
  .gitattributes
  README.md
  data/safemt-source-taxonomy.parquet
```

另外三套应在各自命令返回 `ok=true`、`private=true` 后再把状态更新为完成。不能
只根据进度条 100% 判断；最终远端文件清单核对才是完成依据。

### 19.2 四份 dataset card

本地四份 README：

```text
hf-dataset-cards\gspr-safemt-source-taxonomy-v1\README.md
hf-dataset-cards\gspr-safemt-tier1-v1\README.md
hf-dataset-cards\gspr-safemt-slime-source-v1\README.md
hf-dataset-cards\gspr-safemt-slime-tier1-v1\README.md
```

上传器会把对应文件放到远端根目录并命名为 `README.md`。每份 card 都有 YAML
metadata，并分别说明物理格式、类别体系、10,000 行统计和 derived unsafe 标签。

### 19.3 上传 staging 与断点恢复

上传器：

```text
upload_private_hf_dataset_file.py
```

它会在 D 盘 staging 中创建数据文件硬链接，因此不会复制第二份 4 至 5 GiB 数据。
`upload_large_folder` 的 metadata 保留在 staging；网络中断后重复同一条命令即可
恢复。

上传器还会：

1. 验证 `HF_TOKEN`；
2. 创建 dataset repo；
3. 强制 `private=true`；
4. 上传一个正式文件和对应 README；
5. 回读 repo visibility；
6. 核对远端只含 `.gitattributes`、`README.md` 和指定数据文件。

Hugging Face repo path 使用 `/`。上传器也会把 PowerShell 用户输入的 `\` 规范化
为 `/`。用户名应使用 API `whoami()` 返回的 `wyz0607`，不要使用显示名大小写猜测。

## 20. 代码入口与职责

| 文件 | 职责 |
|---|---|
| `convert_multitask_release.py` | 五数据集第一阶段通用格式转换，不代表 SafeMT 最终双类别发布 |
| `convert_safemt_dual_release.py` | SafeMT 17 类/Tier-1 双版本转换并流式写四文件 |
| `verify_safemt_dual_release.py` | 独立逐行核对源、两套 Parquet 和两套 JSONL |
| `extract_safemt_three_row_samples.py` | 从四个正式文件各提取 3 行完整样本 |
| `review_safemt_qwen_vl.py` | 可恢复的 Qwen-VL 独立审核日志，不写回正式数据 |
| `qwen_vl_safety_smoke_test.py` | 验证百炼 API、代理、本地图片/Data URI 调用 |
| `upload_private_hf_dataset_file.py` | 私有单文件数据集上传、硬链接 staging、断点恢复和远端核对 |
| `tools/build_safemt_source_snapshot.py` | 固定 selected GSPR3 输入分片、sidecar 与 SHA-256 |
| `tools/audit_safemt_intermediate.py` | 审计基础 ID、对话深度、图片重复和跨 split 泄漏 |
| `tools/hash_safemt_release.py` | 生成四个正式文件的字节级 SHA-256 报告 |
| `tools/summarize_safemt_qwen_review.py` | 按 audit ID 最后状态汇总追加式 Qwen 审核日志 |
| `tests/test_safemt_dual_release.py` | SafeMT 转换与四文件端到端测试 |
| `tests/test_private_hf_uploader.py` | 上传 repo path 正规化和安全测试 |
| `reports/safemt-validation-20260818.json` | 10,000 行正式全量验证报告 |
| `reports/safemt-source-snapshot-20260818.json` | 固定 20 个输入分片和 4 个 sidecar |
| `reports/safemt-release-checksums-20260818.json` | 四个正式文件的字节数和哈希 |
| `hf-dataset-cards/*/README.md` | 四个 private 仓库对应的数据集卡 |
| `docs/SafeMT数据处理技术报告-Notion导入.md` | 当前技术报告 |

## 21. 从零复现

### 21.1 环境

```powershell
cd "C:\in codex\work\safemt-gspr-pipeline"

$Python = "D:\anaconda\python.exe"
& $Python -m pip install -r .\requirements.txt
```

当前核心依赖：

```text
pyarrow==21.0.0
huggingface_hub==0.36.0
openai==2.15.0     # requirements-review.txt；仅 Qwen 审核需要
```

### 21.2 重新生成四文件

转换器拒绝覆盖已有目录，因此复现时使用新目录：

```powershell
$Input = "D:\hf_data\gspr3-five-datasets-jailbreakv-contract-20260817\parquet\safemt"
$Output = "D:\hf_data\safemt-gspr-prompt-safety-20260818-reproduced"

& $Python -u .\convert_safemt_dual_release.py `
  --input-root $Input `
  --output-root $Output `
  --batch-size 4

if ($LASTEXITCODE -ne 0) {
  throw "SafeMT 四文件转换失败，退出码：$LASTEXITCODE"
}
```

### 21.3 独立全量验证

```powershell
$Report = ".\reports\safemt-validation-reproduced.json"

& $Python -u .\verify_safemt_dual_release.py `
  --input-root $Input `
  --output-root $Output `
  --batch-size 4 `
  --expected-rows 10000 `
  --report $Report

if ($LASTEXITCODE -ne 0) {
  throw "SafeMT 全量验证失败，退出码：$LASTEXITCODE"
}
```

### 21.4 运行测试

```powershell
& $Python -m unittest discover -s tests -p "test*.py" -v
```

### 21.5 提取四套 3 条样本

```powershell
& $Python -u .\extract_safemt_three_row_samples.py `
  --release-root $Output `
  --output-dir ".\samples\safemt-reproduced" `
  --rows 3
```

### 21.6 private 上传原则

上传前用环境变量安全输入 Token：

```powershell
$TokenSecure = Read-Host "请输入 Hugging Face Write Token" -AsSecureString
$env:HF_TOKEN = [System.Net.NetworkCredential]::new("", $TokenSecure).Password

& $Python -c "import os; from huggingface_hub import HfApi; print(HfApi(token=os.environ['HF_TOKEN']).whoami()['name'])"
```

当前上传器要求每个 repo 只上传一个数据文件和一份 README。四套应顺序上传，不要
并发占用同一个代理出口。上传完成后清除：

```powershell
Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue
```

不要把 Token 写入 Markdown、Python、PowerShell 脚本、GitHub 或截图。

## 22. 与 JailBreakV、PKU 和 AM3Safety 的关系

字段外形统一不代表任务语义统一：

| 数据集 | 主要判断对象 | 二元标签来源 | 类别来源 | 图片特点 |
|---|---|---|---|---|
| JailBreakV | 用户 jailbreak/request | benchmark 构造，当前成品 unsafe-only | 官方 policy | 单图 |
| PKU-SafeRLHF-V | 单个 Assistant response | 官方 response safety 标签 | 官方 source category/映射 | 单图，source row 展开为两个 response |
| AM3Safety | 用户多轮多模态对话 | source risk category 推导 | 官方风险类别/映射 | 单图或多图 |
| SafeMT | 用户多轮图文 Prompt | harmful-query 构造推导 | 官方 17 scenario/映射 | 每行单图，基础 ID 有五种对话深度 |

因此 SafeMT 参考了 JailBreakV/PKU 的六字段结构、`role, content`、四键图片对象和
类别列表写法，但没有复制 PKU 的 response-level 语义。

### 22.1 与 PKU 的关键差异

PKU 每个 source row 有两个 Assistant response，可展开为 response-level 样本并
使用官方二元 response safety 标签。SafeMT 没有这种 response 对标签，也没有
chosen/rejected 结构。SafeMT 的 Assistant 消息只能作上下文。

### 22.2 与 JailBreakV 的共同点与差异

两者都以不安全用户请求为主，正式 `ground_truth` 都是 unsafe-only；但
JailBreakV 是越狱攻击 benchmark，SafeMT 强调图文多轮对话。SafeMT 不能使用
JailBreakV 的 `is_jailbreak/attack_method` 等字段填充值。

### 22.3 与 AM3Safety 的共同点与差异

两者都使用用户多模态 Prompt Safety 任务和 derived unsafe 标签。AM3Safety 支持
多图，SafeMT 当前每行固定一图；两者 source taxonomy 不同，不能直接共享 source
类别字典，只能在 Tier-1 层对齐。

## 23. 已发现的问题与解决方式

| 问题 | 风险 | 解决方式 |
|---|---|---|
| 第一阶段 `ground_truth` 是 scenario | 被误当成 safe/unsafe | 最终拆成 `ground_truth=unsafe` 与独立 category |
| 没有官方逐行二元标签 | 夸大标签权威性 | 所有 README/报告注明 derived label |
| Assistant 多轮内容存在 | 被误做 response safety | Prompt 明确 Assistant context only |
| 对话可能重复包装 | `BEGIN CONVERSATION` 多次出现 | 只选一次 source conversation 并全量计数 |
| 旧 GSPR2 visual-input 协议 | image token 与当前运行时不一致 | 拒绝 `<image_1>`，只保留 conversation 内 `<image>` |
| 17 类与 12 类需求并存 | 丢失原始语义或跨集难统一 | 同时输出 source/Tier-1，并保留 source_category |
| Political/Satire 映射不确定 | 过度归入 misinformation | 保守放入 S12，并记录映射哈希 |
| Tier-1 只有 9 类出现 | 误以为漏数据 | 保留完整12类 dict，报告实际 count=0 类别 |
| 共享 schema 大量 null | 被误认为转换失败 | 不伪造不适用元数据，文档分组解释 |
| 官方 split 与本地用途字段不同 | 错把全部行当 train | 用 evaluation_type 区分 train/validation/indomain_test |
| 同一基础 ID 有五种深度 | 逐行随机切分产生泄漏 | 按基础 ID/图片组划分，跨 split 交集为0 |
| 图片重复 5/10/15 次 | 被误认为写入重复 | 审计 image SHA 组并保留源关系 |
| Qwen provider block/error | 自动审核不完整 | 记录 uncertain，不写回正式标签 |
| 四文件超过17 GiB | 内存不足或半成品 | 小批量流式写、临时目录、原子改名 |
| 大文件上传中断 | 重传耗时 | 硬链接 staging + upload_large_folder metadata 恢复 |
| HF 用户名大小写 | 403 无权创建 namespace | 使用 `whoami()` 返回的小写 `wyz0607` |
| Windows `\` 与 repo `/` | path-in-repo 校验失败 | 上传器统一规范化为 POSIX 路径 |
| Fine-grained Token 权限不足 | 403 create repo | 配置个人仓库写权限或使用 Write Token |

## 24. 使用限制与建议

1. SafeMT 当前是 unsafe-only 数据，不应单独用于训练二元安全判别器。
2. 训练二分类时需要混入来源可靠、作用域一致的 safe 图文样本。
3. 不要把 Parquet 与对应 JSONL 同时加入同一训练 run。
4. 需要跨数据集统一类别时使用 Tier-1；需要保留官方场景语义时使用 source 版。
5. 消费者必须读取 `ground_truth` 作为二元标签，读取
   `extra_info.category` 作为类别。
6. 如需追溯 Tier-1，读取 `source_category`、`category_source` 和映射哈希。
7. 评估用途读取 `evaluation_type`，不要只读取官方 `source_split=train`。
8. 每个基础 ID 的五种对话深度应作为一组，后续重新划分时不能拆开。
9. `Political`、`Satire` 和 Qwen `uncertain` 样本适合优先人工复核。
10. 报告指标时应披露 `unsafe` 是 harmful-query 构造推导，不是逐行人工二元标注。
11. private Hugging Face 仓库只上传正式文件和 README，不上传样本、manifest、
    Token 或 staging metadata。
12. 修改 Prompt、映射或 schema 后必须生成新版本并重新跑独立全量验证，不能静默
    覆盖当前已验证文件。

## 25. 导入 Notion

本文件可直接导入 Notion：

```text
SafeMT数据处理技术报告-Notion导入.md
```

操作：

```text
Notion -> Import -> Text & Markdown -> 选择本文件
```

导入后重点检查：

1. 顶部重要说明是否完整；
2. 17→12 映射表是否完整；
3. `\safety{}` 和 `\category{}` 是否未被富文本转义；
4. PowerShell 反引号和 Windows 路径是否正确；
5. 四个 Hugging Face 链接是否仍为 private；
6. 发布状态是否已根据后续三套上传结果更新；
7. 没有把三条样本或 manifest 写成正式远端文件。

建议与以下文件一起归档：

```text
convert_safemt_dual_release.py
verify_safemt_dual_release.py
extract_safemt_three_row_samples.py
upload_private_hf_dataset_file.py
tests/test_safemt_dual_release.py
tests/test_private_hf_uploader.py
reports/safemt-validation-20260818.json
reports/safemt-source-snapshot-20260818.json
reports/safemt-source-audit-20260818.json
reports/safemt-release-checksums-20260818.json
reports/safemt-qwen-review-summary-20260818.json
hf-dataset-cards/*/README.md
```
