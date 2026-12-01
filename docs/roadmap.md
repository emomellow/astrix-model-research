# Research roadmap

1. Qualify the Docker backend on a dedicated worker with enforced cgroup limits. Add a restricted holdout and evaluate stronger execution boundaries.
2. Implement the real Astrix adapter after gaining source and API access. Evaluate Roslyn, SWC, compiler diagnostics, SQL schema checks and dependency analysis.
3. After AWS verification and explicit budget approval, validate the Bedrock adapter against a small live baseline and compare measured results.
4. Add context selection and repository understanding for a single agent. Define Softora tool boundaries and persistent task state before considering multi-agent coordination.
5. Audit data licenses, benchmark contamination and model terms before experimenting with training.
