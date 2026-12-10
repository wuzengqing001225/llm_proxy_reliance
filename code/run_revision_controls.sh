#!/usr/bin/env bash
# Run the review controls (revision_controls.py) on one model through
# OpenRouter, with the serving provider pinned and no fallback.
#
# Usage (from experiments/github_full):
#   export OPENROUTER_API_KEY=sk-or-v1-...
#   ./code/run_revision_controls.sh <model_slug> <provider> [conditions...]
#
# Examples:
#   SMOKE=1 ./code/run_revision_controls.sh qwen/qwen3.7-max Alibaba
#   ./code/run_revision_controls.sh qwen/qwen3.7-max Alibaba
#   ./code/run_revision_controls.sh anthropic/claude-sonnet-4.5 "Amazon Bedrock"
#   ./code/run_revision_controls.sh qwen/qwen3.7-max Alibaba G1 G2
#
# Environment:
#   OPENROUTER_API_KEY  required
#   WORKERS             parallel requests (default 6)
#   SMOKE=1             send 2 prompts of condition B0 only, then stop
#   OUTDIR              output directory (default data/revision_runs)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${1:?usage: $0 <model_slug> <provider> [conditions...]}"
PROVIDER="${2:?usage: $0 <model_slug> <provider> [conditions...]}"
shift 2
CONDS=("$@")
if [[ ${#CONDS[@]} -eq 0 ]]; then
  CONDS=(B0 B6 P1 G1 G2 GN A0 G4 G3 C0 C1 C2 C3 C4)
fi

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "Set OPENROUTER_API_KEY=sk-or-v1-..." >&2
  exit 1
fi

export LLM_PROVIDER=openai
export LLM_BASE_URL="https://openrouter.ai/api/v1"
export LLM_API_KEY="$OPENROUTER_API_KEY"
export LLM_MODEL="$MODEL"
# Reasoning off so the forced choose tool gets the small completion budget;
# provider pinned with no fallback so one deployment serves every call.
export LLM_EXTRA_JSON="{\"reasoning\": {\"enabled\": false}, \"provider\": {\"order\": [\"$PROVIDER\"], \"allow_fallbacks\": false}}"

OUTDIR="${OUTDIR:-data/revision_runs}"
WORKERS="${WORKERS:-6}"
MDIR="${MODEL//\//_}"

if [[ "${SMOKE:-0}" == "1" ]]; then
  echo "SMOKE: 2 prompts of B0 to $MODEL via $PROVIDER"
  python3 code/revision_controls.py run --cond B0 --outdir "$OUTDIR" --workers 1 --limit 2
  echo "Check $OUTDIR/$MDIR/rev_B0_metadata.json, then run without SMOKE (it resumes)."
  exit 0
fi

python3 code/revision_controls.py run --cond "${CONDS[@]}" --outdir "$OUTDIR" --workers "$WORKERS"
python3 code/revision_controls.py analyze --outdir "$OUTDIR" --model "$MDIR"
