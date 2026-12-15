# QueryForge

**Parameter-Efficient Text-to-SQL Generation with Qwen3**

QueryForge is a local, schema-aware Text-to-SQL project that
investigates how QLoRA fine-tuning affects the execution accuracy
and computational efficiency of quantized large language models.

The project aims to translate natural language questions into
executable SQL queries and present their results through an
interactive local application.

> **Development status:** Early development — project planning
> and repository initialization.

## Overview

Writing SQL requires knowledge of database structures, table
relationships and query syntax. QueryForge explores how a large
language model can use database schema information to generate
SQL from natural language.

The project combines supervised fine-tuning, quantized inference,
database-aware evaluation and local application development.

### Project Objectives

- Generate SQLite queries from natural language questions.
- Incorporate database schemas and table relationships.
- Fine-tune a quantized Qwen3 model using QLoRA.
- Compare pretrained and fine-tuned model performance.
- Measure inference latency, throughput and memory consumption.
- Validate generated SQL before read-only execution.
- Provide an interactive local Gradio application.

## Example

The following example illustrates the intended behavior.

**Database schema**

```text
customers(id, name, country)
orders(id, customer_id, total)
```

**Question**

> Which five customers have spent the most money?

**Expected SQL**

```sql
SELECT
    c.name,
    SUM(o.total) AS total_spending
FROM customers AS c
JOIN orders AS o
    ON c.id = o.customer_id
GROUP BY c.id, c.name
ORDER BY total_spending DESC
LIMIT 5;
```

## Planned System Architecture

```mermaid
flowchart TD
    A["Spider 1.0 Dataset<br/>Questions, SQL targets and schemas"]
    B["Data Processing Pipeline<br/>Schema serialization and tokenization"]
    C["Qwen3<br/>4-bit quantized base model"]

    D["Pretrained Baseline<br/>Zero-shot SQL generation"]
    E["QLoRA Fine-Tuning<br/>Trainable LoRA adapters"]

    F["Evaluation and Benchmarking<br/>Accuracy, latency and memory"]

    G["Local Inference Pipeline<br/>Question and schema to SQL"]
    H["SQL Validation<br/>Read-only query enforcement"]
    I["SQLite Execution"]
    J["Local Gradio Application"]

    A --> B
    B --> C

    C --> D
    C --> E

    D --> F
    E --> F

    F --> G
    G --> H
    H --> I
    I --> J

    classDef dataset fill:#1e293b,stroke:#64748b,color:#f8fafc
    classDef model fill:#0f172a,stroke:#94a3b8,color:#f8fafc
    classDef baseline fill:#172554,stroke:#3b82f6,color:#dbeafe
    classDef training fill:#3b0764,stroke:#a855f7,color:#f3e8ff
    classDef evaluation fill:#134e4a,stroke:#14b8a6,color:#ccfbf1
    classDef application fill:#1e293b,stroke:#64748b,color:#f8fafc

    class A,B dataset
    class C model
    class D baseline
    class E training
    class F evaluation
    class G,H,I,J application
```

## Dataset

The project will use **Spider 1.0**, a cross-domain Text-to-SQL
dataset containing natural language questions, SQL queries and
relational database schemas.

The planned data preparation pipeline includes:

- Database schema extraction and serialization
- Primary and foreign key representation
- Database-level training and validation splits
- Instruction-response formatting
- Qwen3 chat template integration
- Token-length analysis
- Response-only loss masking

The official development split will be reserved for final
evaluation. Training and internal validation databases will be
separated to prevent database-level leakage.

### Dataset Resources

- [Spider Official Website](https://yale-lily.github.io/spider)
- [Spider on Hugging Face](https://huggingface.co/datasets/xlangai/spider)
- [Official Spider Repository](https://github.com/taoyds/spider)

## Model Selection

| Model | Role | Status |
|---|---|---|
| Qwen3-14B | Primary candidate | Feasibility testing pending |
| Qwen3-8B | Fallback candidate | Pending |

Model selection will depend on measured GPU memory consumption,
inference performance and training stability.

Feasibility testing will include forward passes, backward
propagation, optimizer updates and evaluation.

### Model Resources

- [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)
- [Qwen3-14B 4-bit](https://huggingface.co/unsloth/Qwen3-14B-bnb-4bit)
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)

## Training Methodology

QueryForge will use Quantized Low-Rank Adaptation (QLoRA) for
parameter-efficient supervised fine-tuning.

The pretrained model weights will remain frozen in a quantized
representation while lightweight LoRA adapters learn the
task-specific updates.

### Initial Training Configuration

| Hyperparameter | Planned Value |
|---|---|
| Quantization | 4-bit NF4 |
| Double quantization | Enabled |
| Compute precision | BF16 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0 |
| Batch size | 1 |
| Gradient accumulation steps | 16 |
| Effective batch size | 16 |
| Initial sequence length | 512 |
| Target sequence length | 1024 |
| Learning rate | 2e-4 |
| Optimizer | AdamW 8-bit |
| Gradient checkpointing | Enabled |
| Epochs | 1–2 |
| Random seed | 42 |
| Thinking mode | Disabled |

These configurations are provisional and will be adjusted
according to dataset characteristics, hardware feasibility
and validation performance.

## Experimental Design

The primary experiment will compare two configurations of the
same selected base model.

| Configuration | Pretrained Baseline | QLoRA Fine-Tuned |
|---|---|---|
| Base model | Qwen3 | Same Qwen3 model |
| Quantization | 4-bit | 4-bit |
| Adaptation | None | LoRA adapters |
| Training | None | Supervised fine-tuning |
| Thinking mode | Disabled | Disabled |
| Evaluation dataset | Spider 1.0 | Spider 1.0 |
| Database engine | SQLite | SQLite |

Both configurations will use consistent evaluation examples,
database schemas, prompt formatting, generation parameters
and hardware conditions.

## Evaluation Metrics

### SQL Generation Quality

Execution accuracy will serve as the primary evaluation metric.

| Metric | Purpose |
|---|---|
| Execution accuracy | Correctness of query results |
| Exact-match accuracy | Structural SQL agreement |
| SQL component F1 | Agreement across SQL components |
| Parsing validity | Syntactic validity of generated queries |
| Execution success | Proportion of executable queries |
| Invalid query rate | Frequency of invalid predictions |

### Computational Efficiency

- Total and trainable parameter counts
- Trainable parameter percentage
- Training duration
- Peak training and inference GPU memory
- Peak system RAM consumption
- Mean, P50 and P95 inference latency
- Generation throughput in tokens per second
- LoRA adapter storage size

## Planned Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep learning | PyTorch |
| Language models | Qwen3 |
| Model ecosystem | Hugging Face Transformers, Datasets, Tokenizers |
| Fine-tuning | PEFT, TRL, Unsloth |
| Quantization | Bitsandbytes |
| Training utilities | Accelerate, Safetensors |
| Data analysis | NumPy, Pandas |
| Visualization | Matplotlib |
| Database | SQLite |
| Resource monitoring | Psutil |
| Application | Gradio |
| Testing | Pytest |
| Version control | Git, GitHub |

## Target Hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 SUPER |
| GPU memory | 12 GB |
| System memory | 32 GB |
| Host operating system | Windows |

Training and inference requirements will be documented after
hardware feasibility testing.

## Development Roadmap

| Phase | Milestone | Status |
|---|---|---|
| 0 | Project planning and repository initialization | In progress |
| 1 | Environment and dependency setup | Planned |
| 2 | Model feasibility testing | Planned |
| 3 | Dataset exploration | Planned |
| 4 | Dataset preparation and tokenization | Planned |
| 5 | Pretrained baseline evaluation | Planned |
| 6 | QLoRA fine-tuning | Planned |
| 7 | Fine-tuned model evaluation | Planned |
| 8 | Performance benchmarking | Planned |
| 9 | Local Gradio application | Planned |
| 10 | Testing and project finalization | Planned |
| 11 | Publishing and deployment | Deferred |

See the [development roadmap](docs/ROADMAP.md) for detailed
deliverables and acceptance criteria.

## Reproducibility

The project will document dependency versions, model identifiers,
training configurations, dataset splits, hardware specifications
and evaluation procedures.

Experimental results will be saved in structured formats alongside
selected visualizations and analysis.

Installation instructions, benchmark results and application
screenshots will be added as development progresses.