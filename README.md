# Thesis Radar

Thesis Radar is a small hands-on exercise for exploring [Parallel](https://parallel.ai/) APIs by building a cited market map from a natural-language thesis.

It uses [Parallel Search](https://docs.parallel.ai/search-api/search-quickstart), [Parallel Task](https://docs.parallel.ai/task-api/task-quickstart), and [Parallel Deep Research](https://docs.parallel.ai/task-api/task-deep-research) to compare different research strategies behind the same product workflow. Full API docs are available at [docs.parallel.ai](https://docs.parallel.ai/).

## What it does

- Accepts a market thesis, research engine, depth, source budget, and target count.
- Uses Parallel Search for fresh source context.
- Uses Parallel Task to return a structured company map with evidence URLs.
- Loops over broader Search results in compact Task batches when `Balanced` or `Broad` source budget is selected.
- Supports Parallel Deep Research mode with `pro-fast`, `pro`, and `ultra-fast` processors.
- Ranks companies by thesis relevance, confidence, traction, and recruiting fit.
- Shows a market-map table, cluster plot, evidence JSON, company detail panel, recruiter view, and Markdown export.
- Falls back to demo data when `PARALLEL_API_KEY` is missing.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Parallel key to `.env`:

```bash
PARALLEL_API_KEY=your_key_here
```

Run the app:

```bash
python app.py
```

Open http://127.0.0.1:7860.

## Source budgets

- `Lean`: top 5 sources, one Task batch. Best for first live tests.
- `Balanced`: up to 12 sources, split into 3 compact Task batches.
- `Broad`: up to 20 sources, split into 4 compact Task batches.

The loop keeps each Task request under Parallel's input limit while still letting Search cover more of the web.

## Research engines

- `Search + Task Loop`: shows the orchestration layer explicitly. Search discovers sources, Task enriches compact batches, and the app merges the final company table.
- `Deep Research`: gives Parallel a concise research prompt and lets the `pro` / `ultra` processor families perform multi-step web exploration directly.

## Demo mode

If you do not have an API key yet, the app still runs with sample data. You can force that behavior with:

```bash
THESIS_RADAR_FORCE_DEMO=1
```
