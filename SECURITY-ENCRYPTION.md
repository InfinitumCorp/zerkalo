# Security: inf512-v1 encryption in Zerkalo

**There is no "AES-512".** inf512-v1 means *512-bit key material*: a 512-bit master key,
AES-256-GCM, AES-256-XTS (which consumes a 512-bit key as two 256-bit halves), and
SHA-512-based HKDF/HMAC. The reference implementation is vendored unmodified at
`third_party/inf512-v1/` (upstream commit in `third_party/UPSTREAM.md`); the frozen
envelope contract is `third_party/inf512-v1/vectors/inf512-v1.json`.

## What is covered

| Data | Where | How |
|---|---|---|
| Run artifacts: `scenario.json`, `world.json`, `agents.json`, `timeline.json`, `summary.json`, `posts.jsonl`, `replicates.json` | run directory (`runs/<stamp>-<slug>/`) | AES-256-GCM envelopes (`zerkalo/inf5.py` `AtRest`) |
| Forecast artifacts written by `zerkalo report`: `forecast.json`, `report.md`, `report.html` | run directory | AES-256-GCM |
| `comparison.md` / `comparison.json` from `zerkalo compare`, `sweep.md` / `sweep.json` from `zerkalo sweep` | compare or sweep output directory | AES-256-GCM |
| Geo-routing annotation `geo.json` (when the geo switch is on) | run directory | AES-256-GCM |
| Generic file/record secrets (tokens, API responses at rest) | any caller of the port | AES-256-GCM; XTS+HMAC available for ≥16-byte blobs |

Every artifact envelope binds the artifact's file name into the HKDF info string
(`inf512-v1|zerkalo|atrest|<name>`), so an envelope written for one artifact will not
authenticate under another's name even with the correct master key.

The Python port in `zerkalo/inf5.py` reproduces the shared known-answer vectors exactly;
a parity test (`tests/test_inf5_parity.py`) compiles the vendored TypeScript with tsc and
proves Python and Node produce byte-identical GCM and XTS+HMAC envelopes.

## Master key

- **64 random bytes**, hex or base64, in the environment variable `INF512_MASTER_KEY`.
  Generate: `python -c "from zerkalo.inf5 import random_master; print(random_master().hex())"`.
- One key per user/org/device. Never commit a key — not in scenarios, settings, or tests.
- No master key configured → **behaviour is unchanged**: artifacts are plaintext and one
  warning is logged per process. Nothing refuses to start.
- Reading an INF5-encrypted artifact without a master key fails with a clear
  `Inf5Error` ("encrypted but INF512_MASTER_KEY is not set") rather than silently
  returning ciphertext-as-text.

Rotation: re-run with a new `INF512_MASTER_KEY` after migrating data — old envelopes stay
readable by setting the old key for that read; there is no online rotation service. Since
each envelope carries its own random salt (and therefore its own HKDF subkey), rotating
the master only requires re-sealing on write.

`zerkalo export` is the deliberate exception: its CSVs are for spreadsheets and are always
plaintext, even for an encrypted run. For a sealed run (or whenever `INF512_MASTER_KEY` is set) the
CSVs are created owner-only (mode 600) and the command prints a warning on stderr. Delete them or
keep them somewhere protected.

Sealed files are written beside the target and swapped in, so an interrupted write (or in-place
sealing of a legacy file) leaves the previous file intact.

## Migration

Plaintext and pre-inf512 data migrate on read:

- `RunResult.save()` / `generate()` seal whatever they write when a key is set.
- `AtRest.read_bytes()` detects legacy plaintext artifacts, seals them in place on first
  read, then serves decrypted content. An unreadable directory (permissions) degrades to
  serving the plaintext once without failing the read.
- `migrate_to_gcm()` leaves anything with a valid INF5 header untouched. Only call it on
  data you know is legacy: plaintext that happens to begin with a valid 8-byte INF5
  header would be skipped.

Reading a mixed directory works throughout: `open_run_json`/`read_run_text` accept both
envelopes and legacy plaintext.

## What is deliberately NOT covered

- **Transport**: TLS/API traffic to Anthropic, Google, or configured providers is out of
  scope. Keys still travel only in environment variables and are never logged.
- **Searchable fields**: no deterministic encryption, so encrypted artifacts cannot be
  queried by content. Segment/statistical analysis happens before sealing.
- **Third-party internals**: this does not encrypt inside the Anthropic SDK, networkx,
  pydantic, pytest caches, `.venv`, `__pycache__`, or OS temp files.
- **Derived login hashes / passwords**: Zerkalo has no local login system; nothing here
  authenticates humans. Argon2id exists in the reference and is vector-tested, but no
  Zerkalo path derives a master from a password yet.
- **Geo datasets** (`data/geo/*.dat`): checksummed public reference data, kept plaintext.
- **Rollback/reordering**: each envelope is authenticated but an attacker who can replace
  whole files can substitute older valid ones; keep external manifests if that matters.
- WebCrypto/Worker hosts: the vendored `web.ts` provides GCM only; no XTS is faked there,
  and none is needed server-side beyond what `seal_xts` already offers.
- Random 96-bit GCM nonces are safe for ~2³² messages per subkey; fresh salt per envelope.

Not FIPS validated.
