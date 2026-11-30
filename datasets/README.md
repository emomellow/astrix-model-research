# Datasets

Use newline-delimited JSON validated against the `DatasetRecord` model. Include source, license, model ID, quality, version and timestamp. Provenance and permission flags are operator attestations and default to false.

```bash
astrix-research dataset validate artifacts/records.jsonl
astrix-research dataset export artifacts/records.jsonl artifacts/filtered.jsonl --min-quality 0.8
astrix-research dataset export artifacts/records.jsonl artifacts/eligible.parquet --training --split train
```

The optional `analysis` extra enables Parquet. Training mode rejects marked benchmarks, known task IDs, normalized exact prompt matches, records without verified data rights, and records without verified consent. Task IDs determine repeatable splits. Near-duplicate contamination and the veracity of rights attestations need independent review.
