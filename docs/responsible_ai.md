# Responsible AI and Limitations

## Honest claims

- The system gives an estimate, not a guarantee. A merchant makes the final decision.
- Synthetic-data results are a demonstration only. They do not prove real-world accuracy.
- No business validation is claimed until real business owners review the tool.

## Image classifier limits

- The image classifier identifies **food type only**.
- It cannot judge freshness, spoilage or food safety.
- The user interface and API must state this limit near the result.
- Image results must not be used to decide if food is safe to sell.

## Discount recommendations

- Rules are simple and readable. A merchant can see why a suggestion was made.
- The tool never changes prices by itself. The merchant accepts, edits or rejects each
  suggestion.
- The tool does not know costs, margins or local rules unless the merchant provides them.
- Suggestions aim to reduce waste. They do not promise extra profit.

## Data and privacy

- No customer accounts. No customer personal data is collected.
- Uploaded images are processed for the request and not logged.
- Logs contain request ID, model version, latency and confidence only. Logs do not contain
  image content or personal information.
- No secrets or credentials are stored in the repository.

## Bias and fairness

- Synthetic data reflects our assumptions only. Real data may differ by business, area and
  season.
- Small shops with little history may get weaker predictions. The tool should show when a
  prediction has low confidence.

## Failure modes

- Missing model artifact: the API returns a clear error, not a guess.
- Bad input (wrong type, missing field, too large file): the API rejects it safely.
- Model drift: real surplus changes over time. Retraining needs new data and re-evaluation.

## Out of scope

LLM features, RAG, payments, delivery, customer loyalty and full commerce features are not
part of this project.
