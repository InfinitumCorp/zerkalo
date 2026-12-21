# ZERKALO™

**Зеркало, "mirror". A reflexive simulation engine.**
*Forecast the outcome. Then design it.*

Zerkalo builds a synthetic public: hundreds of agents modelled on real audience segments, each with
its own persona, memory, certainty and place in a social graph. You release a message into that
public and watch it spread. It shows who amplifies the message, who resists it, and where opinion
settles. Then you change the premise and run it again against the same public, until the forecast
matches the outcome you need.

Built in-house by Reflexive Control, Moscow.

```
# illustrative console output
  round  0  support ████████················   34%  oppose   29%  exposed    0%
  round  5  support █████████···············   38%  oppose   27%  exposed   23%
  round 10  support ███████████·············   45%  oppose   24%  exposed   31%
```

## How it works

| Stage | Module | What happens |
|---|---|---|
| **01 Mirror the world** | `world.py` | Seed material (news, research, transcripts) becomes a structured world model with facts, stakeholders, fault lines and audience segments. |
| **02 Populate the public** | `personas.py`, `network.py` | A core of LLM-driven agents gets rich personas; a larger procedural crowd fills out the public. A homophilous, preferential-attachment follow graph gives a realistic, heavy-tailed spread of influence. |
| **03 Rehearse the scenario** | `simulation.py` | Each round, agents come online, read a feed (accounts they follow plus trending posts), then post, repost, comment, like or ignore, and their stance shifts. The premise enters through a source account that reaches a set share of the public. LLM agents reason in character; the crowd follows a bounded-confidence opinion model. |
| **04 Read the forecast** | `report.py` | Metrics (support, opposition, exposure, polarization, tipping round, segment shifts, top posts, biggest movers) are turned by an analyst model into a forecast with drivers, risks and recommended adjustments, in Markdown and HTML. |
| **Design the outcome** | `compare.py` | A/B tests premise variants against the *same* world, agents, graph and random stream, so any difference in outcome comes from the message alone. |
| **Find the dose** | `sweep.py` | Varies one setting of a premise (reach, stance, injection round or audience) and reports the response curve against the baseline. |
| **Interview** | `interview.py` | After a run, question any simulated person about why they think what they think. |
| **Rank a draft** | `feed_rank.py` | Scores a draft the way X For You does: predicted action probabilities times the published weights. It does not use raw like counts, and it does not change the rehearsal feed. |

## Install

```bash
pip install -e ".[dev]"
```

Python 3.10+. To use Claude, set `ANTHROPIC_API_KEY` or sign in with `ant auth login`. Or run keyless
open-weight models (no API key, no spend): point `ZERKALO_OPEN_WEIGHTS_URL` at any OpenAI-compatible
server you control — Ollama `http://localhost:11434/v1` by default, llama.cpp, vLLM, LM Studio — and
name that server's models in the scenario's `models:` block (e.g. `agent: qwen3:8b`). If that
server wants a bearer token, set `ZERKALO_OPEN_WEIGHTS_KEY`
(use `https://` unless the server is on this machine; otherwise a warning says the key is unencrypted).

## Use

```bash
# scaffold a scenario
zerkalo init scenarios/my-campaign

# before spending anything: validate the scenario and estimate the model calls (--seeds N, --rounds N).
# It also names the backends that would be asked when that is more than Claude alone
zerkalo check examples/weekend-pedestrian/scenario.yaml
# or set a ceiling: run, compare and sweep don't start if they expect more model calls than this
# (with --resume only the missing runs count). Each command ends by saying what it used
zerkalo run examples/weekend-pedestrian/scenario.yaml --max-calls 150

# offline dry run: no API calls, deterministic synthetic numbers. The run is marked "mock" in summary.json:
# its people can't be reused (--public) or its runs resumed for real, and diff warns when mixed with a real one
zerkalo run examples/weekend-pedestrian/scenario.yaml --mock

# real run with Claude (run and compare write under runs/; --out DIR puts them elsewhere)
zerkalo run examples/weekend-pedestrian/scenario.yaml
# stopping a run part-way (Ctrl+C, an error) keeps the rounds that finished, marked "stopped_early" in
# summary.json; `zerkalo report <run-dir>` writes their forecast

# A/B test every premise in the scenario, plus a no-premise baseline
zerkalo compare examples/weekend-pedestrian/scenario.yaml --report   # --rounds N overrides the scenario, as for run

# compare writes comparison.md (ranking, then which variant moves each segment furthest) and the same
# numbers, plus each variant's spread, as comparison.json. A compare or sweep that is stopped part-way
# (Ctrl+C, an LLM or disk error) still writes them for the runs that finished, marked "Incomplete"

# finish it later: finished runs are kept as they are, only the rest are run (no world or persona calls).
# Also adds a new variant (or sweep value) to a finished one. Premises, rounds, seeds and agent model
# must match what the kept runs used
zerkalo compare examples/weekend-pedestrian/scenario.yaml --resume runs/<compare-dir>

# is the difference real or luck? replay on several random seeds (same world and public)
zerkalo run examples/weekend-pedestrian/scenario.yaml --seeds 5       # mean, range and spread of support
zerkalo compare examples/weekend-pedestrian/scenario.yaml --seeds 5   # adds each variant's gap to the baseline
                                                                      # on the same seed, and how often it wins

# how much reach is enough? replay the premise with one setting (reach, stance or inject_round)
# at each value, against the same public and a no-premise baseline; writes sweep.md and sweep.json
# (support, opposition, exposure and how many people passed the message on at each value)
zerkalo sweep examples/weekend-pedestrian/scenario.yaml --param reach --values 0.05,0.1,0.2,0.4
zerkalo sweep examples/weekend-pedestrian/scenario.yaml --param stance --values -1:1:0.5 --premise B --seeds 3
# --values takes a list and/or inclusive start:stop:step ranges (at most 50 values); --premise picks
# which premise to vary (default: the first)
# who should the message be aimed at? `each` = the whole public, then every segment on its own
# (or name them: --values "all,Drivers & commuters"). reach stays a share of whoever it is aimed at
zerkalo sweep examples/weekend-pedestrian/scenario.yaml --param audience --values each

# (check takes --public too, and then counts no setup calls)
# test another message later against exactly the same people: reuse a finished run's world and public
# (run, compare and sweep; no world or persona calls; from a compare folder pass one of its variants)
zerkalo run examples/weekend-pedestrian/scenario.yaml --public runs/<run-dir>

# rewrite the forecast for a finished run (a compare folder: pass one of its variant runs)
# --scenario FILE uses that scenario's models and geo-routing setting instead of the saved ones
zerkalo report runs/<run-dir>

# what have I run? newest first, with each one's result (--limit N; --json for scripts;
# a folder other than runs/ as the argument)
zerkalo runs

# two finished runs side by side: support, exposure, each segment, and (when both used the same
# public) who ends up supporting it after one message but not the other. --json for the numbers.
# Warns when the comparison isn't like for like: different people, rounds, random seeds, numbers of seeds or models
zerkalo diff runs/<run-a> runs/<run-b>

# who is worth talking to? biggest movers first (--sort influence|support|oppose, --segment, --llm-only)
zerkalo agents runs/<run-dir>

# the run as spreadsheets: timeline.csv, agents.csv, posts.csv (into the run folder, or --out DIR).
# Text that a spreadsheet would run as a formula gets a leading apostrophe, also after a ";", tab or
# line end inside a cell (spreadsheets that split on ";" would start a new cell there).
# If everything lands in one column (Russian and most European Excel), use --delimiter semicolon:
# numbers then get decimal commas, and formulas are also guarded after ",". --delimiter tab also works.
zerkalo export runs/<run-dir>

# which draft would the For You ranking put first? offline: the file gives each draft's predicted
# action probabilities (see examples/drafts.yaml), so no model is called (--json for every contribution)
zerkalo rank examples/drafts.yaml

# question an agent from a finished run (--ask for one question instead of a chat)
zerkalo interview runs/<run-dir> --agent 3
# a focus group: the same question to several people, each in their own conversation (up to 20)
zerkalo interview runs/<run-dir> --agent 3,7,12 --ask "What would change your mind?"
```

Each run writes a folder containing `report.html`, `report.md`, `forecast.json` (the analyst's
forecast), `summary.json`, `timeline.json`, `agents.json` (personas, final stance, memory),
`posts.jsonl` (every post, repost and comment), `world.json` and `scenario.json` (the scenario as run).
`summary.json → spread` says how the premise travelled: shares, comments and the longest repost chain, the
top amplifiers and loudest critics (with agent ids for `zerkalo interview`), and per segment the share of
people who saw it and who passed it on. A no-premise baseline has no `spread`.
`summary.json → answered_by` counts the model calls each backend answered (`claude`, `google`,
`open-weights`, or a configured provider's name): when a Google key or extra providers are set, the
answers may not come from the models the scenario names.
With `--seeds N` the folder describes the first seed; `summary.json → ensemble` holds the spread over
all seeds and `replicates.json` each seed's full summary.

Names, posts and replies are written by a model. Before printing them, `zerkalo` replaces control characters (terminal escape sequences) with `�`; the saved run files are not changed.
In the Markdown reports (`report.md`, `comparison.md`, `sweep.md`) raw HTML, images and links in such text are
escaped, so opening a report in a Markdown viewer does not run or fetch anything from it, and no link can
hide its address behind other words (a bare URL still shows as written).
`report.html` escapes that text and also carries a Content-Security-Policy: a browser opening it runs no script,
loads nothing from a server and submits no form. Reports written earlier get it from `zerkalo report` (which asks the analyst model again).

## Scenario file

```yaml
name: Weekend pedestrian zone
proposition: "Moscow residents support closing the boulevard ring to cars on summer weekends"
goal: increase                 # or decrease
seed_files: [seed/brief.md]
segments:                      # optional; binding names/shares (stance/susceptibility if given), else derived from the seed material
  - { name: Drivers & commuters, share: 0.22, baseline_stance: -0.45, susceptibility: 0.3 }
n_agents: 300                  # whole public
n_llm_agents: 24               # agents that reason with Claude every round
rounds: 10
premise:
  label: A                     # run folder name in `compare`: unique ignoring case, no / \ : * ? etc.
  source: "City news outlet"
  text: "The message under test."
  stance: 0.8                  # direction it pushes (-1 … +1)
  reach: 0.15                  # share of the public the source reaches directly
  inject_round: 2
  # audience: [Drivers & commuters]   # aim the source at some segments; reach is then a share of them.
                                      # Needs `segments`. Omit to reach into the whole public.
variants: [ … ]                # more premises for `zerkalo compare`
models:
  agent: claude-opus-5-5
  analyst: claude-opus-5-5
  agent_effort: low            # effort is the main cost lever for the agent swarm
  analyst_effort: high
  concurrency: 8
```

`stance` and `baseline_stance` run from -1 to +1, `reach` and `susceptibility` from 0 to 1. A number outside
its range is moved to the nearest end, with a warning (`reach: 15` is not 15%: it reaches everyone).

See [`examples/weekend-pedestrian`](examples/weekend-pedestrian) for a complete, fictional example.

## Cost and scale

Each round, roughly `n_llm_agents × active_fraction` agents call the model, plus a few analyst
calls per run for the world, personas and report. The procedural crowd costs nothing, so you can
scale the public with `n_agents` and the depth of reasoning with `n_llm_agents`. Lowering
`agent_effort`, or pointing `models.agent` at a smaller model such as `claude-haiku-5-5`, cuts the
cost of large swarms. `--seeds N` repeats the agent calls N times (the world and personas are built
once; at most 100 seeds). Calls go through the Anthropic SDK with structured outputs, retries and
server-side refusal fallbacks. Any agent decision that fails falls back to the rule model and is
counted in `summary.json → llm_failures` (out of `llm_decisions`); when that is half of them or more,
the run ends with a warning that says why. If 25 decisions have failed and none has ever succeeded
(a mistyped `models.agent`, a bad key), the command stops instead of finishing a rule-only run.
To catch typos before they turn into a huge bill, a scenario is capped at 1,000 `rounds`,
1,000,000 `n_agents` and 5,000 `n_llm_agents`.

## Reading the numbers

Stance runs from −1 (strongly against) to +1 (strongly for). *Support* is the share of agents above
+0.2 and *oppose* the share below −0.2. *Exposure* is the share of agents who saw the premise or a
repost of it. A forecast describes a synthetic public: use it as directional evidence and to compare
messages, not as a poll. `--mock` output is synthetic and only exercises the pipeline.

## Cyber geo-routing

Optional annotations label IP addresses and domain names in a run with country and category
data from the v2fly geoip and geosite lists. The switch is off unless you turn it on, and a
run with it off is unchanged.

```bash
zerkalo settings                   # cyber geo-routing: off
zerkalo settings --geo-routing     # persist on
zerkalo settings --no-geo-routing  # persist off
zerkalo run scenario.yaml --geo-routing
```

The saved switch is `~/.config/zerkalo/settings.json` (`$XDG_CONFIG_HOME/zerkalo/settings.json` when that is set; override the path with
`ZERKALO_SETTINGS_PATH`). For one process, `INFINITUM_GEO_ENABLED=1` or `0` overrides
that file, and `--geo-routing` / `--no-geo-routing` overrides both. A scenario can set
`geo_routing: true` or `false`; omit the key to keep the saved switch. Lists are not
in git. From a checkout:

```bash
python scripts/fetch_geo_dat.py
```

That downloads the pinned v2fly release assets into `data/geo/` and checks them against
`data/geo.lock.json` and the official `.sha256sum` files. See `THIRD_PARTY_NOTICES`.
To keep the lists elsewhere, set `ZERKALO_GEO_DIR` (the fetch script then installs there too) to the folder holding `geoip.dat` and
`geosite.dat`.

## Determinism and scenario rules

Runs with the same scenario and seed are reproducible; when an LLM agent's call fails, the rule-model
fallback draws from a per-(round, agent) RNG, so completion order never changes results. Premise
labels must be unique (case-insensitive) and cannot be `baseline`. Segment shares are normalised so
the population size is exact, and must not sum to zero.

## Ontology (Databricks-style semantic layer)

Zerkalo ships a governed ontology of its own domain: object types, typed links, governed metrics,
lineage, policy-checked actions with dry-run and a hash-chained audit log, plus an MCP-style tool and
loopback REST surface for AI agents. Try `zerkalo ontology tools`. See [docs/ONTOLOGY.md](docs/ONTOLOGY.md).

## Develop

```bash
pytest -q
```

---
Proprietary. © Reflexive Control. All rights reserved.


## Google free AI models (Gemini API free tier)

Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), a Google AI Studio key from the company Google
account, and every LLM call (`make_llm`) goes to Google first. Models are picked
automatically from the live model list (cached ~6 h): agents use the fast tier
(Flash-Lite, Flash, Gemma), analysts the smart tier (Pro, Flash, Gemma), newest stable
version first. On 429, 403, 404, 5xx, timeouts or a geo-block the model is cooled down and
the next one is tried, then the existing backend (Claude or open-weight) answers.
`GEMINI_SMART_MODEL` / `GEMINI_FAST_MODEL` pin a model; `GEMINI_MODELS_JSON` (a JSON list of
model ids) replaces the built-in list used when the live list can't be fetched; `ZERKALO_LLM` set to another
backend (`open-weights` or `claude`) wins over Google; any other value is refused.

- The Gemini API does not serve Russia; there is no proxying around that. A "User location
  is not supported" error just fails over for an hour.
- The free tier lets Google use prompts to improve its products. Never send end-to-end
  encrypted content or keys through it.
- Clients never hold the key; only the server running zerkalo reads `GEMINI_API_KEY`.

## Add any LLM (by configuration)

Set `AI_PROVIDERS_JSON` (a JSON array) and/or `AI_PROVIDERS_FILE` (path to such a file). No
code change. Each entry: `name`, `kind` (`openai` for any OpenAI-compatible host, `anthropic`
for the Messages API, `gemini`), `baseUrl`, `apiKeyEnv` (the NAME of the env var holding the
key), `smart` / `fast` (a list tried in order, or `"auto"` to discover via `GET /models`; give
only one and it serves both roles),
`priority` (a finite number; lower runs first; Google is 10, built-in Claude/open-weight backends come last),
optional `headers` and `enabled` (`true`/`false`, unquoted). Field names are case-sensitive; an unknown one (e.g. `base_url`) is named in a warning. Entries with a literal key (`apiKey`, auth headers, a key
in `apiKeyEnv`, `user:password@` in `baseUrl`) are rejected; a bad entry (or a non-`gemini` one with neither `smart` nor `fast`) is skipped with one warning; a `name` given twice (case-insensitive, across both sources) keeps the first entry and warns. Providers fail over
with the same cool-downs as Google (24 h for a zero-quota 429, `Retry-After` or ~60 s
otherwise), then the next provider answers. A provider whose `apiKeyEnv` is unset is skipped. A key sent to a plain `http://` address on
another machine is used as configured but warned about, since it travels unencrypted.
A `gemini` entry uses only its key and `priority`: models come from Google's live list (or the
`GEMINI_*` settings above), not from `smart` / `fast` / `baseUrl`.

```bash
# 1. OpenAI-compatible host (Mistral; same shape for OpenRouter, Groq, Together, DeepSeek, xAI, vLLM)
export MISTRAL_API_KEY=...
export AI_PROVIDERS_JSON='[{"name":"mistral","kind":"openai","baseUrl":"https://api.mistral.ai/v1","apiKeyEnv":"MISTRAL_API_KEY","smart":["mistral-large-latest"],"fast":["mistral-small-latest"],"priority":20}]'

# 2. Anthropic Messages API, models discovered automatically
export AI_PROVIDERS_JSON='[{"name":"claude","kind":"anthropic","baseUrl":"https://api.anthropic.com/v1","apiKeyEnv":"ANTHROPIC_API_KEY","smart":"auto","fast":"auto","priority":30}]'

# 3. Local Ollama (no key)
export AI_PROVIDERS_JSON='[{"name":"ollama","kind":"openai","baseUrl":"http://localhost:11434/v1","smart":["qwen3:14b"],"fast":["qwen3:8b"],"priority":40}]'
```

`ZERKALO_LLM` pinned to a specific backend still wins over this chain.
