# Working on Mistral 5 Flash

Keep model changes in `model/`, `.env.example`, `README.md`, `BENCHMARKS.md`, and
`AGENTS.md`. Change shared files in the template and use `tools/template_sync.py`
to update this checkout. Never edit `template.lock` by hand.

Keep the exporter, runtime, and core record on the same `STACK_RELEASE`.
Verify checkpoint hashes before export. Never edit the raw snapshot or execute
code from a model repository. Keep `.env`, signing keys, and service state private.

Run `scripts/check-offline.sh` for CPU checks. Preview launcher changes with
`./start.sh --dry-run`. Neither check establishes GPU compatibility.
