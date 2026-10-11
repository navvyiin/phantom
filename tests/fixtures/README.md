# Ground-truth LLM evaluation fixtures

`llm_eval_cases.jsonl` is generated only after a real PHANTOM database contains detections and AIS/scene metadata. Run `build_database_grounded_suite(store, "tests/fixtures/llm_eval_cases.jsonl")` from `phantom.agent.evaluation` after ingestion and database setup.

The generator deliberately fails on an empty database rather than manufacturing ground-truth records. Generated records must retain query fingerprints and source detection IDs. The final dataset must contain at least 60 answerable, database-computed cases and explicit unanswerable cases, and should cover region, size, time, AIS track, spatial anomaly and inter-pass comparison queries. If a required class cannot be grounded from the current database, mark that class as unavailable and acquire suitable data before treating Module 9 as complete.
