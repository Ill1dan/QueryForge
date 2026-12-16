# QueryForge

**Parameter-Efficient Text-to-SQL Generation with Qwen3**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![Model](https://img.shields.io/badge/Model-Qwen3--14B-6C5CE7)
![Fine-Tuning](https://img.shields.io/badge/Fine--Tuning-QLoRA-8E44AD)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

QueryForge is a local, schema-aware Text-to-SQL project that
investigates how parameter-efficient fine-tuning affects SQL
generation accuracy and computational efficiency.

The project uses a 4-bit quantized Qwen3-14B model to generate
SQLite queries from natural language questions and relational
database schemas.

The final application will validate generated SQL, execute safe
read-only queries and present results through an interactive
local interface.

> **Development status:** Model feasibility verified on a
> 12 GB consumer GPU. Spider dataset exploration is the next
> development milestone.

[Feasibility Report](docs/MODEL_FEASIBILITY.md) ·
[Development Roadmap](docs/ROADMAP.md) ·
[Installation](#installation) ·
[Reproducibility](#reproducibility)

## Key Results

| Metric | Verified Result |
|---|---:|
| Base model | Qwen3-14B |
| Quantization | 4-bit NF4 |
| GPU | RTX 4070 SUPER 12 GB |
| Total parameters including adapters | 14,778,792,960 |
| Trainable parameters | 10,485,760 |
| Trainable parameter percentage | 0.0710% |
| LoRA adapter weight storage | 40.00 MiB |
| Maximum tested training sequence | 1,024 tokens |
| Effective batch size | 16 |
| Peak training allocation at 1,024 tokens | 10,455.91 MiB |
| Post-training SQL generation | Successful |

These results come from controlled hardware feasibility
experiments using synthetic Text-to-SQL examples.

Spider execution accuracy and fine-tuning improvements remain
to be evaluated.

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

The following SQL was generated locally by the quantized
Qwen3-14B model during a zero-shot inference experiment.

### Database Schema

```sql
CREATE TABLE departments (
    department_id INTEGER PRIMARY KEY,
    department_name TEXT NOT NULL
);

CREATE TABLE employees (
    employee_id INTEGER PRIMARY KEY,
    employee_name TEXT NOT NULL,
    salary REAL NOT NULL,
    department_id INTEGER,
    FOREIGN KEY (department_id)
        REFERENCES departments(department_id)
);
```

### Natural Language Question

> List the names and salaries of employees who work in the
> Engineering department and earn more than 50000, ordered
> by salary from highest to lowest.

### Generated SQL

```sql
SELECT e.employee_name, e.salary
FROM employees e
JOIN departments d ON e.department_id = d.department_id
WHERE d.department_name = 'Engineering' AND e.salary > 50000
ORDER BY e.salary DESC;
```

### Inference Measurements

| Metric | Result |
|---|---:|
| Input tokens | 186 |
| Generated tokens | 50 |
| Generation latency | 2.468 s |
| Generation throughput | 20.26 tokens/s |
| Peak allocated GPU memory | 9,846.29 MiB |

The generated query was manually verified against the schema
and question. Execution-based evaluation will be performed
using Spider databases.

Measurements represent a single warmed inference run.

## Planned System Architecture

```mermaid
flowchart TD
    A["Spider 1.0 Dataset<br/>Questions, SQL targets and schemas"]
    B["Data Processing Pipeline<br/>Schema serialization and tokenization"]
    C["Qwen3-14B<br/>4-bit NF4 · Frozen base weights"]

    D["Pretrained Baseline<br/>Zero-shot SQL generation"]
    E["QLoRA Fine-Tuning<br/>Rank 8 · Attention adapters"]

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

Qwen3-14B was selected following local inference and QLoRA
training feasibility experiments on an NVIDIA RTX 4070 SUPER.

| Model | Role | Status |
|---|---|---|
| Qwen3-14B | Primary experimental model | Selected |
| Qwen3-8B | Hardware fallback | Available if required |

### Selected Checkpoint

| Property | Configuration |
|---|---|
| Repository | `unsloth/Qwen3-14B-bnb-4bit` |
| Architecture | Qwen3ForCausalLM |
| Transformer layers | 40 |
| Hidden dimension | 5,120 |
| Intermediate dimension | 17,408 |
| Attention heads | 40 |
| Key-value heads | 8 |
| Attention mechanism | Grouped Query Attention |
| Quantized linear layers | 280 |
| Quantization | NF4 with double quantization |
| Compute precision | BF16 |
| Local model cache | 9.262 GiB |

The checkpoint revision is pinned to ensure consistent model
weights and tokenizer configuration across experiments.

Both the pretrained baseline and fine-tuned model will use
the same quantized base checkpoint.

See the [model feasibility report](docs/MODEL_FEASIBILITY.md)
for checkpoint details, architecture inspection and model
selection rationale.

### Model Resources

- [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)
- [Qwen3-14B 4-bit](https://huggingface.co/unsloth/Qwen3-14B-bnb-4bit)
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)

## Training Methodology

QueryForge uses Quantized Low-Rank Adaptation (QLoRA) for
parameter-efficient supervised fine-tuning.

The pretrained model remains frozen in a 4-bit NF4
representation while trainable low-rank matrices adapt
the attention projections.

For a frozen weight matrix W, standard LoRA applies the update

$$
W' = W + \frac{\alpha}{r}BA
$$

where A and B are trainable low-rank matrices, r is the
adapter rank and alpha controls the scaling of the update.

### Adapter Selection

Three rank-8 adapter configurations were compared using the
measured dimensions of the model's linear projections.

| Target Modules | Trainable Parameters | FP32 Weight Storage |
|---|---:|---:|
| Query and value | 5,242,880 | 20.00 MiB |
| All attention projections | 10,485,760 | 40.00 MiB |
| Attention and MLP projections | 32,112,640 | 122.50 MiB |

All four attention projections were selected for the initial
experiments to balance adaptation capacity and GPU memory usage.

### Initial Training Configuration

| Hyperparameter | Value |
|---|---|
| Base model | Qwen3-14B |
| Quantization | 4-bit NF4 |
| Double quantization | Enabled |
| Compute precision | BF16 |
| Adapter precision | FP32 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Physical batch size | 1 |
| Gradient accumulation steps | 16 |
| Effective batch size | 16 |
| Initial sequence length | 512 |
| Extended sequence length tested | 1,024 |
| Learning rate | 2e-4 |
| Weight decay | 0.01 |
| Optimizer | AdamW 8-bit |
| Gradient checkpointing | Enabled |
| Planned epochs | 1–2 |
| Random seed | 42 |
| Thinking mode | Disabled |

Training hyperparameters remain subject to dataset analysis
and validation performance.

### Supervised Learning

Training examples combine database schemas, natural language
questions and reference SQL queries using the Qwen3 chat
template.

Response-only loss masking excludes prompt tokens from the
training loss while preserving attention over the complete
input sequence.

Reference SQL tokens and the end-of-sequence token contribute
to the supervised loss.

## Hardware Feasibility Results

Local experiments verified model loading, forward propagation,
backpropagation, repeated optimizer updates, gradient
accumulation and post-training generation.

### GPU Memory Consumption

| Experiment | Peak Allocated VRAM |
|---|---:|
| Quantized model loading | 9,509.40 MiB |
| LoRA initialization | 9,549.48 MiB |
| General text generation | 9,634.25 MiB |
| Zero-shot SQL generation | 9,846.29 MiB |
| Training forward and backward pass | 9,909.58 MiB |
| 241-token training | 9,930.38 MiB |
| 512-token training | 10,074.80 MiB |
| 512-token training with accumulation | 10,114.80 MiB |
| 1,024-token training with accumulation | 10,455.91 MiB |

GPU allocations are measured using the PyTorch CUDA memory
allocator. Overall device usage also includes CUDA overhead
and other applications.

### Sequence-Length Comparison

| Metric | 512 Tokens | 1,024 Tokens |
|---|---:|---:|
| Gradient accumulation | 16 | 16 |
| Effective batch size | 16 | 16 |
| Peak allocated VRAM | 10,114.80 MiB | 10,455.91 MiB |
| Peak reserved VRAM | 10,368 MiB | 10,718 MiB |
| Retained allocation | 9,602.31 MiB | 9,602.32 MiB |
| Mean warmed optimizer update | 13.528 s | 23.520 s |
| Completed optimizer updates | 3/3 | 3/3 |

The 512-token configuration was selected as the initial
training budget because it provides greater GPU memory
headroom.

The 1,024-token configuration completed all feasibility
experiments with limited remaining device memory.

### Experimental Scope

The feasibility experiments used synthetic examples to
verify computational correctness and hardware compatibility.
Training durations include diagnostic operations.

Dataset-level accuracy, generalization, extended training
stability and fine-tuning improvements remain open
experimental questions.

[Read the complete model feasibility report](docs/MODEL_FEASIBILITY.md)

## Experimental Design

The primary experiment will compare two configurations of the
same selected base model.

| Configuration | Pretrained Baseline | QLoRA Fine-Tuned |
|---|---|---|
| Base model | Qwen3-14B | Qwen3-14B |
| Quantization | 4-bit NF4 | 4-bit NF4 |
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

## Technology Stack

The project combines the following technologies across its
implemented and planned development phases.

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

## Development Hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 SUPER |
| GPU memory | 12 GB |
| System memory | 32 GB |
| Host operating system | Windows |

All model feasibility experiments were conducted locally
using this hardware configuration.

| Resource Measurement | Result |
|---|---:|
| Maximum tested training sequence | 1,024 tokens |
| Peak allocated training VRAM | 10,455.91 MiB |
| Peak reserved training VRAM | 10,718.00 MiB |
| Peak process working set | 5,482.61 MiB |
| Peak sampled system RAM | 14.88 GiB |
| Model cache storage | 9.262 GiB |

The process working set was measured during a 1,024-token
experiment. System-wide RAM usage was sampled separately
during a 512-token experiment.

The model was explicitly assigned to GPU 0 without configured
CPU or disk model offloading.

## Development Roadmap

| Phase | Milestone | Status |
|---|---|---|
| 0 | Project planning and repository initialization | Complete |
| 1 | Environment and dependency setup | Complete |
| 2 | Model feasibility testing | Verified |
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

## Installation

The current development environment has been verified on
Windows 11 using Python 3.12 and an NVIDIA RTX 4070 SUPER.

### Prerequisites

- Windows 11, 64-bit
- Python 3.12
- Git
- NVIDIA GPU with a compatible NVIDIA driver
- PowerShell

### 1. Clone the repository

```powershell
git clone https://github.com/Ill1dan/QueryForge.git
Set-Location QueryForge
```

### 2. Create a virtual environment

```powershell
py -3.12 -m venv .venv
```

### 3. Activate the project environment

```powershell
. .\scripts\activate.ps1
```

The activation script configures the virtual environment and
project-local caches for pip, Hugging Face, PyTorch and Triton.

Run the activation script whenever opening a new PowerShell
session for this project.

### 4. Install dependencies

```powershell
python -m pip install pip==26.3.1
python -m pip install -r requirements.txt
```

### 5. Verify the installation

```powershell
python -m pip check
python .\scripts\verify_gpu.py
python .\scripts\verify_training_stack.py
python .\scripts\verify_quantization.py
```

These scripts verify the development environment without
requiring a pretrained model or dataset download.


### 6. Download the Quantized Model

```powershell
python .\scripts\download_model.py
```

The script downloads a pinned Qwen3-14B checkpoint and verifies
the Safetensors shard structure.

The measured local model cache occupies approximately 9.26 GiB.
Additional disk space is required for the Python environment,
temporary files and compilation caches.

### 7. Verify Model Loading

```powershell
python .\scripts\inspect_qwen.py
python .\scripts\load_model.py
```

### 8. Generate SQL

```powershell
python .\scripts\verify_inference.py --sql
```

This command runs a synthetic Text-to-SQL example using
the locally cached model.

### 9. Verify QLoRA Training

```powershell
python .\scripts\inspect_lora_targets.py
python .\scripts\verify_lora.py
python .\scripts\verify_backward.py
```

Run a complete training and evaluation smoke test:

```powershell
python .\scripts\verify_optimizer.py --sequence-length 512 --gradient-accumulation 16 --evaluate
```

The verification script performs three optimizer updates and
generates SQL using the updated adapters.

The synthetic training adapters are discarded when the
process exits.

## Verified Development Environment

| Component | Version or Specification |
|---|---|
| Operating system | Windows 11 Pro |
| GPU | NVIDIA GeForce RTX 4070 SUPER |
| GPU memory | 12 GB |
| Compute capability | 8.9 |
| System memory | 32 GB |
| Python | 3.12.10 |
| PyTorch | 2.11.0+cu128 |
| PyTorch CUDA build | 12.8 |
| Transformers | 5.18.0 |
| Unsloth | 2026.12.9 |
| PEFT | 0.22.0 |
| TRL | 1.19.0 |
| Accelerate | 1.16.0 |
| Bitsandbytes | 0.51.0 |
| Triton Windows | 3.6.0.post26 |

## Environment Verification

| Test | Result |
|---|---|
| CUDA availability | Passed |
| FP32 matrix multiplication | Passed |
| Native BF16 computation | Passed |
| Training library imports | Passed |
| NF4 quantization | Passed |
| Double quantization | Passed |
| Quantized forward propagation | Passed |
| Gradient propagation through frozen weights | Passed |
| Triton kernel compilation and execution | Passed |
| Clean virtual environment reproduction | Passed |

The dependency environment was recreated in a separate virtual
environment on the same Windows host. All 88 pinned packages
matched the original installation, and all three diagnostic
scripts completed successfully.

### Known Environment Limitations

- Unsloth uses PyTorch attention because xFormers failed to
  load with the installed PyTorch build.
- The Windows environment reports a multiprocessing
  redirection limitation during initialization.
- Training with 1,024 active tokens leaves limited GPU memory
  headroom on the tested 12 GB GPU.
- Initial training iterations may incur additional kernel
  compilation and initialization overhead.
- Extended training stability on real Spider examples
  remains to be evaluated.

The verified inference and training smoke tests completed
successfully under these conditions.

## Reproducibility

QueryForge uses pinned dependencies, an isolated virtual
environment and a fixed model checkpoint revision.

### Pinned Model

```text
unsloth/Qwen3-14B-bnb-4bit
```

### Checkpoint Revision

```text
b455922269e4678c84f854fe38a6993d73614a1e
```

### Reproducibility Measures

- Pinned Python dependency versions.
- Project-local model and compilation caches.
- Explicit model checkpoint revision.
- Fixed random seed for adapter initialization.
- Verified GPU and quantization configuration.
- Consistent non-thinking chat templates.
- Deterministic decoding for controlled generation.
- Reusable hardware and training verification scripts.
- CUDA synchronization for timing measurements.

Future experiments will record dataset splits, training
configurations, evaluation metrics and benchmark results
in structured formats.

Downloaded datasets, model weights, adapter checkpoints,
environment credentials and temporary training outputs
are excluded from version control.

## Documentation

| Document | Description |
|---|---|
| [Development Roadmap](docs/ROADMAP.md) | Development phases and acceptance criteria |
| [Model Feasibility Report](docs/MODEL_FEASIBILITY.md) | Hardware experiments, model selection and memory measurements |
| [Changelog](CHANGELOG.md) | Version history and notable project changes |