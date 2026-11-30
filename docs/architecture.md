# Architecture

The CLI consumes validated YAML configuration and a versioned pilot task set. The provider protocol accepts typed requests and returns text, usage, elapsed time and stop reasons. The fixture provider is deterministic. The Bedrock adapter uses Converse with injectable clients so the same request and error translation paths can be tested offline.

The repair loop submits a request, verifies its response with the Python AST verifier, and returns structured diagnostics to the provider. It stops on valid syntax, a repeated diagnostic signature or the configured attempt limit. The verifier compiles an AST for syntax checking without executing the resulting code. The external Astrix verifier has a protocol contract and awaits access to the actual engine.

The benchmark writes schema-versioned reports with the task manifest hash. Dataset ingestion validates JSONL and applies provenance, secret and training eligibility checks. SQLite budget reservations use a write transaction to avoid overlapping authorizations. Long-term context selection, persisted agent state and Softora integration are tracked in the roadmap.

Phase 2 adds a functional verifier over an execution backend protocol. Expected outputs stay in the host-side oracle and each case uses a separate runtime. The Docker backend is optional and fails closed if limits cannot be enforced. A future remote backend can implement the same protocol after an independent security review.
