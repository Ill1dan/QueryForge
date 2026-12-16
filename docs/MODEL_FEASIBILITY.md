# QueryForge — Model Feasibility Report

## 1. Objective

This report evaluates the feasibility of running and fine-tuning
Qwen3-14B locally for schema-aware Text-to-SQL generation on a
consumer GPU with 12 GB of VRAM.

The feasibility study investigates model loading, quantized inference,
parameter-efficient fine-tuning, gradient computation, optimizer
updates, sequence-length scalability and post-training generation.

The selected model will serve as the common foundation for the
pretrained baseline and QLoRA fine-tuning experiments.

## 2. Hardware and Software Environment

### Hardware

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 SUPER |
| GPU memory | 12 GB |
| Compute capability | 8.9 |
| System RAM | 32 GB |
| Operating system | Windows |
| Native BF16 support | Available |

### Software

| Library | Version |
|---|---|
| Python | 3.12.10 |
| PyTorch | 2.11.0+cu128 |
| CUDA runtime build | 12.8 |
| NumPy | 2.2.6 |
| Unsloth | 2026.12.9 |
| Transformers | 5.18.0 |
| PEFT | 0.22.0 |
| TRL | 1.19.0 |
| Bitsandbytes | 0.51.0 |
| Accelerate | 1.16.0 |
| Triton Windows | 3.6.0.post26 |

The experiments were conducted using a native Windows Python
virtual environment.

Unsloth selected PyTorch attention after xFormers failed to load
with the installed PyTorch build.

## 3. Model Selection

Qwen3-14B was selected as the primary candidate, with Qwen3-8B
retained as a fallback for hardware compatibility issues.

| Property | Value |
|---|---|
| Model | Qwen3-14B |
| Checkpoint | `unsloth/Qwen3-14B-bnb-4bit` |
| Architecture | Qwen3ForCausalLM |
| Transformer layers | 40 |
| Hidden dimension | 5,120 |
| Intermediate dimension | 17,408 |
| Attention heads | 40 |
| Key-value heads | 8 |
| Attention mechanism | Grouped Query Attention |
| Quantization | NF4 4-bit |
| Double quantization | Enabled |
| Compute precision | BF16 |
| Thinking mode | Disabled |

### Checkpoint revision

```text
b455922269e4678c84f854fe38a6993d73614a1e
```

The pinned checkpoint provides a consistent model foundation
across experiments.

## 4. Checkpoint and Loading Verification

The quantized checkpoint was downloaded and cached locally.

| Metric | Result |
|---|---:|
| Weight shards | 2 |
| Indexed tensors | 1,843 |
| Weight storage | 9.247 GiB |
| Model cache | 9.262 GiB |
| Measured loading duration | 11.54 s |
| GPU allocation after loading | 9,509.40 MiB |
| GPU reservation after loading | 9,516.00 MiB |
| Quantized linear layers | 280 |

The tensor names in both Safetensors shards were checked against
the checkpoint index.

All inspected model parameters were located on `cuda:0`.
Runtime inspection confirmed NF4 quantization, double quantization
and BF16 computation.

The model loader explicitly targeted GPU 0. CPU and disk model
offloading were not configured.

## 5. LoRA Target Module Analysis

The quantized transformer projections were inspected before
adapter initialization.

| Projection | Input | Output | Count |
|---|---:|---:|---:|
| `q_proj` | 5,120 | 5,120 | 40 |
| `k_proj` | 5,120 | 1,024 | 40 |
| `v_proj` | 5,120 | 1,024 | 40 |
| `o_proj` | 5,120 | 5,120 | 40 |
| `gate_proj` | 5,120 | 17,408 | 40 |
| `up_proj` | 5,120 | 17,408 | 40 |
| `down_proj` | 17,408 | 5,120 | 40 |

The number of trainable parameters introduced by a standard
LoRA projection is

$$
P_{\text{LoRA}} = r(d_{\text{in}} + d_{\text{out}})
$$

Three rank-8 configurations were evaluated analytically using
the observed projection dimensions.

| Target configuration | Trainable parameters | FP32 adapter storage |
|---|---:|---:|
| Query and value | 5,242,880 | 20.00 MiB |
| All attention projections | 10,485,760 | 40.00 MiB |
| Attention and MLP projections | 32,112,640 | 122.50 MiB |

All four attention projections were selected for the initial
training experiments to balance adaptation capacity and memory
requirements.

## 6. QLoRA Configuration

| Hyperparameter | Value |
|---|---|
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Bias training | Disabled |
| Gradient checkpointing | Enabled |
| Adapter precision | FP32 |
| Optimizer | AdamW 8-bit |
| Learning rate | 2e-4 |
| Weight decay | 0.01 |
| Physical batch size | 1 |
| Gradient accumulation | 16 |
| Effective batch size | 16 |
| Random seed | 42 |

Unsloth's automatic conversion of the frozen 4-bit base to INT8
was disabled for these experiments.

Standard gradient checkpointing was enabled. Unsloth smart
activation offloading was disabled under this configuration.

### Parameter efficiency

| Property | Measured value |
|---|---:|
| Total parameters including adapters | 14,778,792,960 |
| Frozen parameters | 14,768,307,200 |
| Trainable parameters | 10,485,760 |
| Trainable percentage | 0.0710% |
| Adapted projections | 160 |
| Trainable adapter tensors | 320 |
| Adapter weight storage | 40.00 MiB |
| Gradient storage | 40.00 MiB |
| Optimizer tensor storage | 20.3145 MiB |

All pretrained parameters remained frozen during the gradient
verification experiments.

## 7. Inference Feasibility

Initial inference experiments used greedy decoding with Qwen3
thinking mode disabled.

A warm-up generation preceded each measured generation.
CUDA synchronization was used for timing.

| Metric | General inference | Text-to-SQL |
|---|---:|---:|
| Input tokens | 24 | 186 |
| Generated tokens | 54 | 50 |
| Generation latency | 2.615 s | 2.468 s |
| Generation throughput | 20.65 tokens/s | 20.26 tokens/s |
| Peak allocated VRAM | 9,634.25 MiB | 9,846.29 MiB |

### Sample Text-to-SQL generation

The synthetic database contained employee and department tables
connected through a foreign key.

**Question**

List the names and salaries of employees who work in the
Engineering department and earn more than 50000, ordered by
salary from highest to lowest.

**Generated SQL**

```sql
SELECT e.employee_name, e.salary
FROM employees e
JOIN departments d ON e.department_id = d.department_id
WHERE d.department_name = 'Engineering' AND e.salary > 50000
ORDER BY e.salary DESC;
```

Manual inspection confirmed that the generated query used the
expected columns, join condition, filters and ordering.

## 8. Training Feasibility

The training experiments used a controlled synthetic
Text-to-SQL example.

The prompt contained a database schema and natural language
question. The supervised response contained the reference SQL
and EOS token.

Prompt labels were masked using `-100` to restrict loss
computation to the response.

Synthetic SQL comments extended the prompt to the required
sequence lengths without truncating the schema or target SQL.

### Forward and backward verification

| Metric | Result |
|---|---:|
| Sequence length | 241 |
| Supervised tokens | 55 |
| Initial loss | 0.768744 |
| Peak allocated VRAM | 9,909.58 MiB |
| Trainable tensors | 320 |
| Missing gradients | 0 |
| Frozen parameters receiving gradients | 0 |
| Gradient storage | 40.00 MiB |

The initial backward pass produced 160 nonzero LoRA B gradients
and zero nonzero LoRA A gradients, consistent with standard LoRA
initialization. Subsequent optimizer updates produced nonzero
gradients for both matrices.

### Sequence-length and accumulation experiments

Each configuration completed three consecutive optimizer updates.

| Sequence length | Accumulation | Peak allocated | Peak reserved | Retained allocation |
|---:|---:|---:|---:|---:|
| 241 | 1 | 9,930.38 MiB | 10,068 MiB | 9,602.30 MiB |
| 512 | 1 | 10,074.80 MiB | 10,368 MiB | 9,602.31 MiB |
| 512 | 16 | 10,114.80 MiB | 10,368 MiB | 9,602.31 MiB |
| 1,024 | 16 | 10,455.91 MiB | 10,718 MiB | 9,602.32 MiB |

Retained allocation was measured after releasing temporary
outputs and clearing gradients.

No persistent increase in retained PyTorch allocation was
observed across the three updates within each experiment.

### Training loss

| Update | 512 tokens | 1,024 tokens |
|---:|---:|---:|
| 1 | 0.765911 | 0.779491 |
| 2 | 0.493305 | 0.518479 |
| 3 | 0.259008 | 0.282665 |

Both experiments used gradient accumulation of 16.

Loss decreased on the repeated synthetic training example.
These measurements establish optimization behaviour on that
example. Generalization requires independent evaluation.

### Training duration

| Metric | 512 tokens | 1,024 tokens |
|---|---:|---:|
| First optimizer update | 19.011 s | 41.959 s |
| Second optimizer update | 13.546 s | 23.496 s |
| Third optimizer update | 13.510 s | 23.544 s |
| Mean duration of updates 2–3 | 13.528 s | 23.520 s |

First-update durations include initialization and potential
compilation overhead.

The reported durations also include diagnostic operations,
including gradient verification.

## 9. Post-Training Evaluation

Three accumulated optimizer updates were followed by SQL
generation with the updated adapters active in the same process.

Evaluation used a separate synthetic database containing books
and authors.

**Question**

List the titles and author names of books published after 2015,
ordered by publication year from newest to oldest.

**Generated SQL**

```sql
SELECT books.title, authors.author_name
FROM books
JOIN authors ON books.author_id = authors.author_id
WHERE books.publication_year > 2015
ORDER BY books.publication_year DESC;
```

### Evaluation measurements

| Metric | 512-token training | 1,024-token training |
|---|---:|---:|
| Evaluation input tokens | 178 | 178 |
| Generated tokens | 43 | 43 |
| Generation latency | 2.822 s | 2.821 s |
| Generation throughput | 15.24 tokens/s | 15.24 tokens/s |
| Peak allocated evaluation VRAM | 9,980.12 MiB | 9,981.90 MiB |
| EOS reached | Yes | Yes |

The model successfully transitioned from training to inference
with gradient tracking disabled and the default LoRA adapter
active.

The generated SQL was semantically correct by manual inspection.

## 10. System Memory Measurements

Total system memory usage was sampled approximately every
100 milliseconds during a separate 512-token training and
evaluation experiment.

| Metric | Result |
|---|---:|
| Total system RAM | 31.92 GiB |
| Initial system usage | 9.52 GiB |
| Peak sampled system usage | 14.88 GiB |
| Minimum available system RAM | 17.04 GiB |
| Monitoring samples | 737 |
| Experiment duration | 74.07 s |

An additional 1,024-token experiment measured the Windows
process peak working set directly from the training interpreter.

| Metric | Result |
|---|---:|
| Peak process working set | 5,482.61 MiB |
| Process RSS after training | 2,245.25 MiB |
| Process RSS after evaluation | 2,427.86 MiB |

A Windows Task Manager observation during the 512-token
experiment showed approximately 11.1 GB of dedicated GPU
memory and 0.2 GB of shared GPU memory in use across the system.

These measurements came from separate runs and represent
different memory scopes.

## 11. Model Selection Decision

Qwen3-14B was selected as the base model for both the
pretrained baseline and QLoRA fine-tuning experiments.

The model successfully completed:

- Offline quantized loading.
- Schema-aware SQL generation.
- Rank-8 LoRA adapter initialization.
- Supervised forward and backward propagation.
- AdamW 8-bit optimizer updates.
- Gradient accumulation across 16 microbatches.
- Training at 512 and 1,024 active tokens.
- Post-training SQL generation.

The initial sequence-length budget is 512 tokens.

The 1,024-token configuration remains an extended candidate
because of its limited GPU memory headroom. One evaluation
warm-up observation reported only 156.23 MiB of free device
memory.

The final training sequence length will be informed by Spider
token-length analysis.

Qwen3-8B remains available as a fallback if larger-scale
training proves unreliable.

## 12. Experimental Limitations

- Training experiments used repeated synthetic examples.
- Only three optimizer updates were performed per configuration.
- Effective batch size was verified computationally using
  repeated copies of the same example.
- Long-duration training stability remains unverified.
- SQL correctness was reviewed manually without execution.
- Inference measurements were collected from individual warmed
  generations.
- Shared GPU memory was observed through a system-wide snapshot
  during the 512-token configuration.
- CPU and disk model offloading were not explicitly enabled.
- System RAM peaks and process RAM peaks were measured in
  separate experiments.
- Adapter checkpoint persistence and reloading remain pending.
- No Spider baseline or fine-tuned accuracy has been established.

Formal evaluation will use independent database splits and
consistent generation settings.

## 13. Reproduction

Run the following commands from the repository root using
PowerShell after preparing the documented Python environment.

### Environment activation

```powershell
. .\scripts\activate.ps1
```

### Model download and verification

```powershell
python .\scripts\download_model.py
python .\scripts\load_model.py
```

### Inference verification

```powershell
python .\scripts\verify_inference.py
python .\scripts\verify_inference.py --sql
```

### LoRA verification

```powershell
python .\scripts\inspect_lora_targets.py
python .\scripts\verify_lora.py
python .\scripts\verify_backward.py
```

### Optimizer verification

```powershell
python .\scripts\verify_optimizer.py

python .\scripts\verify_optimizer.py --sequence-length 512

python .\scripts\verify_optimizer.py --sequence-length 512 --gradient-accumulation 16
```

### Training and evaluation

```powershell
python .\scripts\verify_optimizer.py --sequence-length 512 --gradient-accumulation 16 --evaluate
```

### Extended sequence-length experiment

```powershell
$env:QUERYFORGE_MAX_SEQUENCE_LENGTH = "1024"

try {
    python .\scripts\verify_optimizer.py --sequence-length 1024 --gradient-accumulation 16 --evaluate
}
finally {
    Remove-Item Env:\QUERYFORGE_MAX_SEQUENCE_LENGTH -ErrorAction SilentlyContinue
}
```

The experiments load the pinned checkpoint from the local
cache after download. Training verification scripts do not
persist adapter checkpoints.

Exact performance measurements may vary with GPU availability,
background applications, kernel compilation and system state.