# Legacy pilot replay fixture

`legacy-pilot-replay.json.gz` keeps the 40 recorded scenarios, episode configurations, action sequences, and SHA-256 digests needed to replay the original three-action migration pilot offline. It excludes full step observations, model prompts, token arrays, and provider responses. Each expected digest was computed from the original archived Episode after schema validation and canonical serialization, before any replay under test.

The fixture includes the source HF repository, immutable revision, original archive checksum and each episode's archive member path. The complete original records are preserved in the private HF archive. Do not regenerate expected digests from the current implementation to make a failing test pass; investigate any behavior or schema change against the original evidence. Separate action-space tests cover loading records with missing legacy action-space metadata.
