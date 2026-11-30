# Training research plan

Candidate methods include supervised fine-tuning, LoRA, QLoRA, preference optimization, distillation, continued pretraining, quantization and independent model evaluation. Add a separate optional training environment after the target hardware and Python/library matrix are verified.

For each method, record model and tokenizer revisions, precision, quantization, total and active parameters, optimizer and activation memory, CPU/GPU and interconnect, dataset version and rights, contamination checks, evaluation protocol, expected tokens and wall time, pricing source, budget and approval. For Qwen3-Coder-Next, expert sparsity reduces active compute while all weights still need storage and an explicit placement or offload plan. No training job or model weight download is part of this phase.
