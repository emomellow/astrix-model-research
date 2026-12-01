# Datasets

Use newline-delimited JSON validated against the `DatasetRecord` model. Include source, license, model ID, quality, version and timestamp. Provenance and permission flags are operator attestations and default to false.

```bash
astrix-research dataset validate artifacts/records.jsonl
astrix-research dataset export artifacts/records.jsonl artifacts/filtered.jsonl --min-quality 0.8
astrix-research dataset export artifacts/records.jsonl artifacts/eligible.parquet --training --split train
```

The optional `analysis` extra enables Parquet. Training mode rejects marked benchmarks, known task IDs, normalized exact prompt matches, records without verified data rights, and records without verified consent. Task IDs determine repeatable splits. Near-duplicate contamination and the veracity of rights attestations need independent review.

Phase 2 calculates quality status and training eligibility after loading a record. Training also requires a real-provider record, provenance, an exact match between the stored final response and the successful isolated verification attempt, and passing functional cases. Mock records and syntax-only results remain available for analysis. The import checks declared evidence, which still needs a provenance audit before training. Contamination checks normalize Unicode, punctuation and spacing and detect embedded copies of known benchmark prompts. Paraphrases still require external review.
