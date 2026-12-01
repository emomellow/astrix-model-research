# Enhanced verification v0.2

Select the new protocol explicitly with `astrix-evaluate init artifacts/v2.jsonl --count 5 --verification-protocol 2`. Use the existing generate, evaluate, split, merge and report commands from the same Git commit. The JSONL header binds artifact schema, prompt version, benchmark digest and source commit. Version 1 remains the CLI default for compatibility. Existing journals keep their protocol and continue to require their original source checkout. The offline evaluation notebook explicitly selects v0.2.

## Output and interface validation

The extractor accepts raw Python, or a single matching Markdown fence with optional prose outside it. It rejects ambiguous, unmatched and unsupported fences. Multi-file tasks accept the existing JSON module map, including a single JSON fence, and reject duplicate module names. The original model reply remains in the response. The candidate audit records the extracted source, strategy, parser diagnostic, static validity and measured preparation time.

The interface check verifies module-scope synchronous functions and whether the declared positional signature accepts the argument count. It recognizes declarations in supplied sibling modules and checks explicitly named pilot modules. AST inspection cannot prove behavior, nor does it resolve dynamically constructed function bindings, arbitrary decorators or external modules. The independent functional verdict still comes from Docker. No candidate code is executed on the host.

## Repair and comparison

The initial reply is shared. Raw Vanilla evaluates it without fence normalization. Parser-normalized Vanilla runs the held-out cases on the extracted source without the semantic gate or repair. Enhanced v0.2 adds static interface checks and the diagnostic, contract and regenerate strategies in that order. Repeated diagnoses can advance to an unused strategy. Repeated candidates are identified from extracted source where available. After the final allowed strategy, a repeated candidate stops with a distinct reason. Infrastructure failures await verification and ambiguous inference attempts are not retried. The approval, Budget Guard and three-repair ceiling still apply.

Feedback includes allowlisted codes and failed diagnostic-case counts only. Held-out inputs, expected values and case IDs stay outside the prompt. The protocol uses held-out outcomes for comparisons. The repository's task cases are visible to readers, so a separate private holdout is needed for claims of blind external validity.

Report mode entries distinguish Raw Vanilla, Parser-normalized Vanilla, Enhanced v0.1 and Enhanced v0.2. A report only populates its own protocol's Enhanced result. The two v0.2 gains use matched tasks: parser gain compares raw with normalized, while repair gain compares normalized with final Enhanced. The latter captures the combined effect of the semantic gate and any repairs. Their denominators exclude unobservable infrastructure outcomes.

## Additional JSON metrics

Raw format validity, normalized syntax validity, entrypoint validity and parser recovery describe initial candidates. Parser recovery counts normalized syntax successes among candidates that fail the raw format. Semantic diagnostic coverage is the fraction of observed failing feedback attempts with an interface code. Strategy success is the fraction of observed attempts for each strategy that pass feedback checks. Repeated failure rate counts matching failure signatures across consecutive observed repairs. Termination reasons are per task. Verification overhead sums measured pre-sandbox feedback preparation; Docker case time is reported separately. No counterfactual request savings or invoiced experiment cost is available, so those fields are null. Estimated usage-based cost and cost per successful task retain their existing meaning.

## Historical user-provided v0.1 pilot

For source commit `94b301d34e3b3c5b77c2bbea95268b19c32a55a9`, the project operator reports a five-task Bedrock Converse pilot on `qwen.qwen3-coder-next` in `eu-west-2`. The reported Vanilla and Enhanced functional correctness was 60% and 80%, and syntax validity was 80% and 100%. The operator reported a 20 percentage point absolute gain, 33.33% relative gain, 50% repair success, and API cost estimates of USD 0.00086430 and USD 0.00127758. The weights were unchanged. These historical observations were not independently reproduced here and do not establish general model performance or equivalence to another model.
