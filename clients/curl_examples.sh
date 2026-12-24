#!/usr/bin/env bash
# LLM_API_KEY=... clients/curl_examples.sh
set -euo pipefail

BASE_URL="${LLM_BASE_URL:-http://127.0.0.1:8080/v1}"
# Read the key from a file descriptor, so it does not show up in the process list.
api() { curl -fsS -H @<(echo "Authorization: Bearer ${LLM_API_KEY:?set LLM_API_KEY}") "$@"; }

echo "== Health, needs no key"
curl -fsS "${BASE_URL%/v1}/health"

echo -e "\n\n== Models"
api "$BASE_URL/models"

echo -e "\n\n== Chat"
api "$BASE_URL/chat/completions" -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "What is the capital of France? Answer with one word."}],
  "max_tokens": 2048
}'

echo -e "\n\n== Streaming"
api -N "$BASE_URL/chat/completions" -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Count from 1 to 40, separated by spaces."}],
  "max_tokens": 2048,
  "stream": true
}'
