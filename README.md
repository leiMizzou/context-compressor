# 📦 context-compressor

Zero-dependency context compression for LLM agents. Save tokens by intelligently summarizing older conversation history.

## Features

- **TextRank Summarization** — Extractive summarization using TF-IDF + PageRank-like sentence ranking
- **Sliding Window** — Keep recent messages full, compress older ones
- **Importance Filtering** — Detect and preserve decisions, errors, URLs, money amounts, code blocks
- **Token Estimation** — Model-aware token counting without tiktoken
- **Multi-Format** — OpenAI messages, plain text, markdown
- **Compression Stats** — Detailed ratio reporting

## Quick Start

```bash
# No dependencies needed!
curl -O https://raw.githubusercontent.com/leiMizzou/context-compressor/main/context_compressor.py

# Compress OpenAI messages
python context_compressor.py compress messages.json --ratio 0.5

# Analyze token usage
python context_compressor.py analyze messages.json

# Quick stats
python context_compressor.py stats messages.json

# Compress from stdin
cat context.txt | python context_compressor.py compress -
```

## Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| `sliding_window` | Keep N recent messages, summarize rest | Chat agents |
| `importance` | Keep only high-importance messages | Long conversations |
| `hybrid` | Importance filter + sliding window | General use (default) |

## CLI Options

```
compress  - Compress context
  --ratio      Target compression ratio (0.0-1.0, default: 0.5)
  --strategy   sliding_window, importance, or hybrid
  --window     Sliding window size (default: 10)
  --threshold  Importance score threshold (default: 1.5)
  --model      Model for token estimation (gpt-4, claude, default)
  -o           Output file
  -q           Quiet (suppress stats)

analyze   - Analyze token usage breakdown by role
  --json       Output as JSON

stats     - Quick statistics (tokens, messages, roles)
```

## Importance Detection

The compressor automatically detects and preserves:
- 🎯 **Decisions** — "decided", "agreed", "confirmed"
- 🐛 **Errors** — "error", "bug", "crash"
- 🔗 **URLs** — http/https links
- 💰 **Money** — $amounts, USD/EUR/CNY
- 🔐 **Security** — passwords, keys, tokens
- 📝 **Code blocks** — fenced code
- 📅 **Dates** — YYYY-MM-DD format

## License

MIT
