# Amazon Bedrock and budget

The intended deployment is `qwen.qwen3-coder-next` in `eu-west-2`. The project brief reports pending AWS account verification. The CLI runs the mock provider and supports offline estimates. The estimate prints the configured regional pricing provenance. Reference prices in the YAML are unverified project inputs.

Before a separately authorized live experiment, verify account access, model availability for the selected region and current prices using the official Bedrock console and pricing page. Record the official HTTPS pricing source and verification date in the model YAML. Review the maximum cost across all requests, retries and repair attempts, then obtain explicit user approval. The guarded adapter requires explicit configuration opt-ins, confirmation, recent official pricing, regional access confirmation and a caller-supplied conservative input token bound. Runtime boto3 authentication uses the AWS environment, including `AWS_BEARER_TOKEN_BEDROCK` where appropriate.

The default total limit is USD 50, with USD 5 per experiment and USD 0.10 per request. SQLite tracks upper-bound reservations by UTC day and experiment, including possibly billed failed attempts. Reservations are not reconciled against invoices automatically and cover only requests using this ledger.

In the AWS Billing console, set an AWS Budgets cost alert for actual and forecast usage before starting a live experiment. Verify alert recipients, review Cost Explorer and the invoice, and monitor credit balance and expiration. Application limits and budget notifications do not provide an account-wide hard spending cap. No cloud resources are needed for the offline workflow.

Each retry reserves a new upper bound before sending a request. SQLite serializes budget updates with an immediate write transaction. A response with valid usage settles its reservation at the reported token cost. Failures with unknown usage keep the reserved upper bound, which is shown separately from settled cost in the ledger. An actual cost above its estimate is recorded in full and may block later requests. The estimate CLI is a dry run and does not create a reservation.
