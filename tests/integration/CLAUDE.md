Suites here:
- `test_e2e_quick_tasks.py` and `test_bug_fixes_verification.py` (`live_server`): API tests that need only a local API
  and no model call. CI's "Live server tests" job (KAN-286) starts the API and runs them. Locally: start
  `.venv/bin/python -m uvicorn operon.api.server:app --port 8080` (`.venv\Scripts\python` on Windows) with `GEMINI_API_KEY=fake-test-key`,
  `OPERON_ALLOW_UNAUTHENTICATED=true` and `CORS_ORIGINS=http://localhost:3000,http://example.com`, then run them with
  `OPERON_RUN_LIVE_SERVER_TESTS=true` and `-m live_server -o addopts=""`.
- `test_live_execution.py` (`live_server`, capability regression gate): real model key and a real Windows desktop. Opt-in, never in CI.
- `test_upload_file_native_integration.py` (headed Windows, native OS file picker). Opt-in.
Don't run the opt-in ones unless explicitly asked (see the `live_server` note in the root CLAUDE.md).
