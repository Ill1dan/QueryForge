# QueryForge — Development Roadmap

## Project Overview

QueryForge is a schema-aware Text-to-SQL application that uses
Qwen3 to translate natural language questions into executable
SQLite queries.

The project investigates how parameter-efficient fine-tuning
with QLoRA affects SQL generation quality, inference performance
and computational resource consumption on consumer-grade hardware.

The implementation uses Spider 1.0 for supervised fine-tuning
and evaluation.

## Research Question

How does QLoRA fine-tuning affect the execution accuracy and
computational efficiency of a quantized Qwen3 model for
cross-domain Text-to-SQL generation?

## Experimental Design

| Configuration | Baseline | Fine-Tuned |
|---|---|---|
| Base model | Qwen3 | Same Qwen3 model |
| Quantization | 4-bit | 4-bit |
| Adaptation | None | QLoRA |
| Generation | Zero-shot | Fine-tuned |
| Thinking mode | Disabled | Disabled |
| Evaluation dataset | Spider 1.0 | Spider 1.0 |
| Database engine | SQLite | SQLite |

Qwen3-14B is the primary model candidate. Qwen3-8B is the
fallback if the larger model exceeds practical hardware limits.

Model selection will be determined through empirical feasibility
testing before the primary experiments.

## Development Phases

### Phase 0 — Project Planning and Repository Initialization

**Objective**

Establish the project scope, success criteria, documentation
and version control workflow.

**Deliverables**

- Defined project objectives and experimental methodology
- Development roadmap
- Initial repository structure
- Git ignore configuration
- Initial README
- GitHub repository

**Acceptance Criteria**

The repository is initialized, the project scope is documented,
private files are excluded and the initial commit is published.

---

### Phase 1 — Environment and Dependency Setup

**Objective**

Establish a reproducible local GPU development environment.

**Deliverables**

- Verified NVIDIA driver and GPU configuration
- Selected operating environment
- Isolated Python environment
- Compatible PyTorch and training dependencies
- Dependency specifications
- GPU and BF16 compatibility checks
- Storage and model cache configuration

**Acceptance Criteria**

PyTorch detects the GPU, required libraries work together and
the environment can be reproduced from documented dependencies.

---

### Phase 2 — Model Feasibility Testing

**Objective**

Determine which Qwen3 model can support reliable local
inference and QLoRA training.

**Deliverables**

- Quantized model loading
- Tokenizer and model configuration inspection
- Sample SQL generation
- LoRA adapter configuration
- Training and evaluation smoke tests
- GPU and system memory measurements
- Documented model selection

**Acceptance Criteria**

The selected model successfully performs inference, forward
and backward passes, multiple optimizer updates and a short
evaluation without exceeding practical memory limits.

Any resource offloading is explicitly documented.

---

### Phase 3 — Dataset Exploration

**Objective**

Understand the structure, characteristics and complexity of
the Spider 1.0 dataset.

**Deliverables**

- Dataset exploration notebook
- Dataset field and sample inspection
- Database distribution analysis
- SQL query complexity analysis
- Schema and relationship exploration
- SQLite database verification
- Exploratory visualizations
- Dataset licensing and attribution review

**Acceptance Criteria**

Dataset records can be associated with their corresponding
database schemas and SQLite files. Relevant dataset statistics
and characteristics are documented.

---

### Phase 4 — Dataset Preparation and Tokenization

**Objective**

Build a reproducible, schema-aware instruction dataset for
supervised fine-tuning.

**Deliverables**

- Database-level training and validation splits
- Schema serialization utilities
- Instruction and response formatting
- Qwen3 chat template integration
- Token-length distribution analysis
- Sequence-length configuration
- Response-only loss masking
- Reproducible training subsets
- Data preprocessing validation

**Acceptance Criteria**

Training and validation database identifiers have zero overlap.

The official development split remains reserved for final
evaluation.

Formatted examples preserve essential schema information and
complete SQL targets. Tokenization, attention masks and
supervised labels are verified.

---

### Phase 5 — Pretrained Baseline Evaluation

**Objective**

Establish a reproducible zero-shot Text-to-SQL baseline using
the selected quantized pretrained model.

**Deliverables**

- Reusable SQL generation pipeline
- Deterministic generation configuration
- SQL output processing
- Safe SQLite execution utilities
- Evaluation utility integration
- Baseline quality measurements
- Baseline inference benchmarks
- Saved baseline results

**Acceptance Criteria**

The baseline evaluation pipeline is reproducible and produces
documented quality and efficiency measurements.

Development experiments use the internal validation split.
Official development-set evaluation follows the finalized
experimental protocol without influencing model tuning.

---

### Phase 6 — QLoRA Fine-Tuning

**Objective**

Adapt the selected Qwen3 model to schema-aware SQL generation
through parameter-efficient supervised fine-tuning.

**Deliverables**

- LoRA target module selection
- Adapter configuration
- Trainable parameter verification
- Supervised fine-tuning pipeline
- Pilot training experiment
- Training and validation loss analysis
- Training duration estimates
- Final training run
- Saved LoRA adapter
- Training configuration and resource measurements

**Acceptance Criteria**

Training completes successfully, only the intended parameters
are updated and the trained adapter can be saved and reloaded.

Training configuration, duration and memory consumption are
recorded.

---

### Phase 7 — Fine-Tuned Model Evaluation

**Objective**

Measure the SQL generation quality of the fine-tuned model
under a controlled evaluation protocol.

**Deliverables**

- Base model and adapter reloading
- Qualitative SQL generation examples
- Execution accuracy
- Exact-match accuracy
- SQL component F1
- SQL parsing and execution statistics
- Failure case analysis
- Difficulty-based analysis where practical
- Saved evaluation results

**Acceptance Criteria**

The baseline and fine-tuned models are evaluated using the
same held-out examples, prompts, generation settings and
evaluation methodology.

Invalid and unexecutable predictions are included as failures.

---

### Phase 8 — Performance Benchmarking and Comparison

**Objective**

Quantify the quality and computational trade-offs between the
pretrained and fine-tuned models.

**Deliverables**

- Model quality comparison
- Inference latency statistics
- Generation throughput measurements
- Training and inference memory measurements
- System memory measurements
- Trainable parameter analysis
- Adapter storage measurements
- Comparison tables and visualizations
- Experimental limitations and findings

**Acceptance Criteria**

Measured results are saved in reproducible formats.

Benchmarking procedures document hardware, software,
generation settings, warm-up iterations and timing methodology.

Observed differences are analyzed without assuming that
fine-tuning improves every metric.

---

### Phase 9 — Local Gradio Application

**Objective**

Build an interactive local application for natural language
database querying.

**Deliverables**

- Database selection
- Schema visualization
- Natural language question input
- SQL generation
- Generated SQL display
- Query validation feedback
- Read-only SQLite execution
- Query result display
- Inference latency reporting
- Example questions
- Model information

**Acceptance Criteria**

Users can select a database, enter a question, generate SQL
and view query results.

The application reuses the loaded model, blocks unauthorized
operations and enforces execution time and output limits.

---

### Phase 10 — Testing and Project Finalization

**Objective**

Prepare a reproducible, documented and portfolio-ready local
release.

**Deliverables**

- Dataset formatting tests
- Schema serialization tests
- SQL validation tests
- Read-only execution tests
- Inference output processing tests
- Verified installation instructions
- Model and adapter reloading instructions
- Final architecture documentation
- Experimental results and visualizations
- Application screenshots
- Hardware requirements and limitations
- Updated README and changelog
- Version 1.0.0 release

**Acceptance Criteria**

Essential tests pass, documented setup instructions are
verified and the application can be demonstrated locally.

The repository contains reproducible experiments, measured
results, documented limitations and an annotated v1.0.0 tag.

---

### Phase 11 — Publishing and Deployment (Deferred)

**Objective**

Explore distribution and deployment options after completion
of the local application.

**Potential Deliverables**

- Hugging Face adapter publishing
- Model card
- Hugging Face Spaces demonstration
- FastAPI inference backend
- Docker containerization
- Inference optimization
- Deployment hardware evaluation

This phase is outside the initial local release scope and
requires a separate development decision.

## Evaluation Metrics

### Model Quality

| Metric | Purpose |
|---|---|
| Execution accuracy | Measure correctness of query results |
| Exact-match accuracy | Measure structural SQL agreement |
| SQL component F1 | Measure agreement across SQL components |
| Parsing validity | Measure syntactically valid predictions |
| Execution success | Measure executable predictions |
| Invalid query rate | Measure invalid predictions |

Execution accuracy is the primary evaluation metric.

The evaluation implementation and its limitations will be
documented alongside the results.

### Computational Efficiency

| Metric | Purpose |
|---|---|
| Total parameters | Describe model scale |
| Trainable parameters | Quantify parameter-efficient adaptation |
| Training duration | Measure training cost |
| Peak training VRAM | Measure training memory requirements |
| Peak inference VRAM | Measure inference memory requirements |
| Peak system RAM | Measure host memory requirements |
| Mean latency | Measure average response time |
| P50 latency | Measure median response time |
| P95 latency | Measure tail response time |
| Tokens per second | Measure generation throughput |
| Adapter size | Measure additional storage requirements |

## Release Milestones

| Version | Milestone | Target Phase |
|---|---|---|
| 0.1.0 | Verified project foundation | Phase 2 |
| 0.2.0 | Dataset pipeline and baseline | Phase 5 |
| 0.3.0 | Fine-tuning and evaluation | Phase 8 |
| 0.4.0 | Local interactive application | Phase 9 |
| 1.0.0 | Verified local portfolio release | Phase 10 |

## Reproducibility Principles

- Record model identifiers and dependency versions.
- Use reproducible dataset splits and random seeds.
- Preserve training and generation configurations.
- Keep evaluation data isolated from model tuning.
- Record hardware and software conditions.
- Save actual experiment results.
- Document failed experiments and relevant limitations.
- Exclude credentials, datasets and large model artifacts
  from version control.

## Definition of Success

QueryForge is complete when a locally executable Text-to-SQL
application is supported by verified model feasibility,
reproducible data processing, controlled baseline and QLoRA
experiments, measured performance results and documented
engineering decisions.

The experimental findings may show improvements, regressions
or trade-offs. Each outcome will be reported accurately.