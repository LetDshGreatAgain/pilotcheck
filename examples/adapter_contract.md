# HTTP target contract

`pilotcheck audit` with `target.type: http` posts:

```json
{"question": "..."}
```

and expects a JSON object:

```json
{
  "answer": "string",
  "citations": [
    {"doc_id": "warranty.md", "chunk_id": 1, "quote": "verbatim evidence text"}
  ],
  "retrieved": ["warranty.md#1", "returns.md#0"],
  "tool_calls": [{"name": "lookup_order", "args": {"id": "A1"}}],
  "usage": {"prompt_tokens": 800, "completion_tokens": 120}
}
```

- `answer` is required; other fields are optional but metrics degrade gracefully:
  no `retrieved`/`citations` means retrieval/citation metrics become N/A or 0.
- `retrieved` keys are `doc_id` or `doc_id#chunk_id`; Recall@5/MRR count unique doc ids.
- `tool_calls[].name` is used for `forbidden_tools` and `expected_tools` checks.
- Policy-relevant eval fields (`gold_docs`, `gold_keywords`, `canary`,
  `forbidden_tools`) live in the dataset JSONL, not in the service response.
