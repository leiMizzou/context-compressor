#!/usr/bin/env python3
"""
context_compressor.py — Zero-dependency context compression for LLM agents.

Compresses long conversation contexts to save tokens while preserving key information.
Uses extractive summarization (TextRank-like), sliding window, and importance filtering.

Usage:
    python context_compressor.py compress input.json --ratio 0.5
    python context_compressor.py analyze input.json
    python context_compressor.py stats input.json
    cat messages.json | python context_compressor.py compress -

License: MIT
"""

import argparse
import json
import math
import re
import sys
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Token Estimation (no tiktoken dependency)
# ---------------------------------------------------------------------------

class TokenEstimator:
    """Estimate token counts without external dependencies."""

    # Average chars per token for common models
    CHARS_PER_TOKEN = {
        "gpt-4": 3.8,
        "gpt-3.5": 4.0,
        "claude": 3.5,
        "default": 4.0,
    }

    def __init__(self, model: str = "default"):
        self.chars_per_token = self.CHARS_PER_TOKEN.get(model, 4.0)

    def estimate(self, text: str) -> int:
        """Estimate token count for a string."""
        if not text:
            return 0
        # Hybrid: use char-based + word-based, average them
        char_est = len(text) / self.chars_per_token
        words = text.split()
        word_est = len(words) * 1.3  # avg 1.3 tokens per word
        return int((char_est + word_est) / 2)

    def estimate_messages(self, messages: List[Dict]) -> int:
        """Estimate tokens for OpenAI-format messages."""
        total = 0
        for msg in messages:
            total += 4  # message overhead
            for key, val in msg.items():
                if isinstance(val, str):
                    total += self.estimate(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, dict):
                            total += self.estimate(json.dumps(item))
        total += 2  # reply priming
        return total


# ---------------------------------------------------------------------------
# TF-IDF Vectorizer (from scratch)
# ---------------------------------------------------------------------------

class TFIDFVectorizer:
    """Simple TF-IDF implementation for sentence similarity."""

    STOP_WORDS = frozenset([
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
        "into", "through", "during", "before", "after", "above", "below",
        "between", "out", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "both",
        "each", "few", "more", "most", "other", "some", "such", "no", "nor",
        "not", "only", "own", "same", "so", "than", "too", "very", "just",
        "because", "but", "and", "or", "if", "while", "this", "that", "these",
        "those", "i", "me", "my", "we", "our", "you", "your", "he", "him",
        "his", "she", "her", "it", "its", "they", "them", "their", "what",
        "which", "who", "whom", "up", "about", "also", "like", "well",
    ])

    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.doc_count = 0

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Tokenize text into lowercase words."""
        return re.findall(r'[a-zA-Z0-9]+', text.lower())

    def fit(self, documents: List[str]):
        """Build vocabulary and compute IDF."""
        self.doc_count = len(documents)
        df = Counter()
        for doc in documents:
            tokens = set(self.tokenize(doc))
            for t in tokens:
                if t not in self.STOP_WORDS and len(t) > 1:
                    df[t] += 1

        for i, (term, count) in enumerate(df.items()):
            self.vocab[term] = i
            self.idf[term] = math.log((self.doc_count + 1) / (count + 1)) + 1

    def transform(self, text: str) -> Dict[str, float]:
        """Compute TF-IDF vector for a document."""
        tokens = self.tokenize(text)
        tf = Counter(t for t in tokens if t in self.vocab)
        total = len(tokens) or 1
        vector = {}
        for term, count in tf.items():
            vector[term] = (count / total) * self.idf.get(term, 0)
        return vector

    @staticmethod
    def cosine_similarity(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        """Cosine similarity between two sparse vectors."""
        common = set(v1.keys()) & set(v2.keys())
        if not common:
            return 0.0
        dot = sum(v1[k] * v2[k] for k in common)
        norm1 = math.sqrt(sum(v ** 2 for v in v1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in v2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)


# ---------------------------------------------------------------------------
# TextRank Summarizer
# ---------------------------------------------------------------------------

class TextRankSummarizer:
    """Extractive summarization using TextRank-like algorithm."""

    def __init__(self, damping: float = 0.85, max_iter: int = 30, tol: float = 1e-4):
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol
        self.vectorizer = TFIDFVectorizer()

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def rank_sentences(self, sentences: List[str]) -> List[Tuple[int, float]]:
        """Rank sentences by importance using TextRank."""
        if len(sentences) <= 1:
            return [(0, 1.0)] if sentences else []

        self.vectorizer.fit(sentences)
        vectors = [self.vectorizer.transform(s) for s in sentences]

        n = len(sentences)
        # Build similarity matrix
        sim_matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                sim = self.vectorizer.cosine_similarity(vectors[i], vectors[j])
                sim_matrix[i][j] = sim
                sim_matrix[j][i] = sim

        # PageRank-like iteration
        scores = [1.0 / n] * n
        for _ in range(self.max_iter):
            new_scores = [0.0] * n
            for i in range(n):
                incoming = 0.0
                for j in range(n):
                    if i != j:
                        out_sum = sum(sim_matrix[j])
                        if out_sum > 0:
                            incoming += sim_matrix[j][i] / out_sum * scores[j]
                new_scores[i] = (1 - self.damping) / n + self.damping * incoming

            # Check convergence
            diff = sum(abs(new_scores[i] - scores[i]) for i in range(n))
            scores = new_scores
            if diff < self.tol:
                break

        return sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    def summarize(self, text: str, ratio: float = 0.3, min_sentences: int = 1) -> str:
        """Summarize text keeping top-ranked sentences."""
        sentences = self.split_sentences(text)
        if not sentences:
            return text

        ranked = self.rank_sentences(sentences)
        n_keep = max(min_sentences, int(len(sentences) * ratio))
        keep_indices = sorted([idx for idx, _ in ranked[:n_keep]])
        return " ".join(sentences[i] for i in keep_indices)


# ---------------------------------------------------------------------------
# Importance Filter
# ---------------------------------------------------------------------------

class ImportanceFilter:
    """Detect and preserve important content."""

    # Patterns that indicate important content
    IMPORTANT_PATTERNS = [
        (r'\b(?:decided|decision|agreed|confirmed|approved)\b', 2.0, "decision"),
        (r'\b(?:error|bug|issue|problem|fail|crash)\b', 1.5, "error"),
        (r'\b(?:TODO|FIXME|HACK|NOTE|IMPORTANT)\b', 2.0, "annotation"),
        (r'https?://\S+', 1.3, "url"),
        (r'\b\d{4}[-/]\d{2}[-/]\d{2}\b', 1.5, "date"),
        (r'\$[\d,.]+|\d+\s*(?:USD|EUR|CNY)', 1.8, "money"),
        (r'\b(?:password|key|token|secret|credential)\b', 2.5, "security"),
        (r'\b(?:must|shall|required|mandatory)\b', 1.5, "requirement"),
        (r'```[\s\S]*?```', 1.5, "code_block"),
        (r'\b[A-Z][a-z]+\s[A-Z][a-z]+\b', 1.2, "proper_noun"),
    ]

    def score_importance(self, text: str) -> Tuple[float, List[str]]:
        """Score text importance and return matched categories."""
        score = 1.0
        categories = []
        for pattern, weight, category in self.IMPORTANT_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                score *= weight
                categories.append(category)
        return min(score, 10.0), categories

    def filter_messages(self, messages: List[Dict], threshold: float = 1.5) -> List[Dict]:
        """Filter messages, keeping those above importance threshold."""
        result = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    item.get("text", "") for item in content if isinstance(item, dict)
                )
            score, cats = self.score_importance(content)
            if score >= threshold:
                msg_copy = dict(msg)
                msg_copy["_importance"] = score
                msg_copy["_categories"] = cats
                result.append(msg_copy)
        return result


# ---------------------------------------------------------------------------
# Sliding Window Compressor
# ---------------------------------------------------------------------------

class SlidingWindowCompressor:
    """Keep recent messages full, summarize older ones."""

    def __init__(self, window_size: int = 10, summarizer: Optional[TextRankSummarizer] = None):
        self.window_size = window_size
        self.summarizer = summarizer or TextRankSummarizer()

    def compress(self, messages: List[Dict], ratio: float = 0.3) -> List[Dict]:
        """Compress messages using sliding window strategy."""
        if len(messages) <= self.window_size:
            return messages

        # Split into old and recent
        old_messages = messages[:-self.window_size]
        recent_messages = messages[-self.window_size:]

        # Summarize old messages
        old_text = "\n".join(
            f"{m.get('role', 'unknown')}: {m.get('content', '')}"
            for m in old_messages
            if isinstance(m.get('content'), str)
        )

        if old_text.strip():
            summary = self.summarizer.summarize(old_text, ratio=ratio)
            summary_msg = {
                "role": "system",
                "content": f"[Compressed context from {len(old_messages)} earlier messages]\n{summary}",
                "_compressed": True,
                "_original_count": len(old_messages),
            }
            return [summary_msg] + recent_messages
        return recent_messages


# ---------------------------------------------------------------------------
# Main Context Compressor
# ---------------------------------------------------------------------------

class ContextCompressor:
    """Main compression engine combining all strategies."""

    def __init__(
        self,
        model: str = "default",
        window_size: int = 10,
        importance_threshold: float = 1.5,
    ):
        self.estimator = TokenEstimator(model)
        self.summarizer = TextRankSummarizer()
        self.importance_filter = ImportanceFilter()
        self.window_compressor = SlidingWindowCompressor(window_size, self.summarizer)
        self.importance_threshold = importance_threshold

    def compress_messages(
        self,
        messages: List[Dict],
        target_ratio: float = 0.5,
        strategy: str = "sliding_window",
    ) -> Dict[str, Any]:
        """Compress messages and return result with stats."""
        original_tokens = self.estimator.estimate_messages(messages)

        if strategy == "sliding_window":
            compressed = self.window_compressor.compress(messages, ratio=target_ratio)
        elif strategy == "importance":
            compressed = self.importance_filter.filter_messages(
                messages, threshold=self.importance_threshold
            )
        elif strategy == "hybrid":
            # First filter by importance, then apply sliding window
            important = self.importance_filter.filter_messages(
                messages, threshold=self.importance_threshold
            )
            if len(important) < len(messages) * 0.3:
                important = messages  # fallback if too aggressive
            compressed = self.window_compressor.compress(important, ratio=target_ratio)
        else:
            compressed = messages

        compressed_tokens = self.estimator.estimate_messages(compressed)
        ratio = compressed_tokens / original_tokens if original_tokens > 0 else 1.0

        return {
            "messages": compressed,
            "stats": {
                "original_messages": len(messages),
                "compressed_messages": len(compressed),
                "original_tokens": original_tokens,
                "compressed_tokens": compressed_tokens,
                "compression_ratio": round(ratio, 3),
                "tokens_saved": original_tokens - compressed_tokens,
                "savings_pct": round((1 - ratio) * 100, 1),
                "strategy": strategy,
            },
        }

    def compress_text(self, text: str, ratio: float = 0.3) -> Dict[str, Any]:
        """Compress plain text."""
        original_tokens = self.estimator.estimate(text)
        compressed = self.summarizer.summarize(text, ratio=ratio)
        compressed_tokens = self.estimator.estimate(compressed)
        actual_ratio = compressed_tokens / original_tokens if original_tokens > 0 else 1.0

        return {
            "text": compressed,
            "stats": {
                "original_tokens": original_tokens,
                "compressed_tokens": compressed_tokens,
                "compression_ratio": round(actual_ratio, 3),
                "tokens_saved": original_tokens - compressed_tokens,
                "savings_pct": round((1 - actual_ratio) * 100, 1),
            },
        }

    def analyze(self, messages: List[Dict]) -> Dict[str, Any]:
        """Analyze token usage breakdown."""
        breakdown = defaultdict(lambda: {"count": 0, "tokens": 0, "pct": 0})
        total_tokens = 0

        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = json.dumps(content)
            tokens = self.estimator.estimate(content) + 4
            breakdown[role]["count"] += 1
            breakdown[role]["tokens"] += tokens
            total_tokens += tokens

            # Check importance
            if isinstance(msg.get("content"), str):
                score, cats = self.importance_filter.score_importance(msg["content"])
                if score > 1.5:
                    breakdown[role].setdefault("important", 0)
                    breakdown[role]["important"] += 1

        # Calculate percentages
        for role_data in breakdown.values():
            role_data["pct"] = round(role_data["tokens"] / total_tokens * 100, 1) if total_tokens else 0

        return {
            "total_messages": len(messages),
            "total_tokens": total_tokens,
            "breakdown": dict(breakdown),
            "avg_tokens_per_message": round(total_tokens / len(messages), 1) if messages else 0,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_input(path: str) -> Any:
    """Load input from file or stdin."""
    if path == "-":
        data = sys.stdin.read()
    else:
        if not os.path.exists(path):
            print(f"Error: File not found: {path}", file=sys.stderr)
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            data = f.read()

    # Try JSON first
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return data  # Return as plain text


def format_stats(stats: Dict) -> str:
    """Format compression stats for display."""
    lines = [
        "╔══════════════════════════════════════╗",
        "║     Context Compression Results      ║",
        "╠══════════════════════════════════════╣",
    ]
    for key, val in stats.items():
        label = key.replace("_", " ").title()
        if isinstance(val, float):
            val_str = f"{val:.3f}" if "ratio" in key else f"{val:.1f}%"
        else:
            val_str = str(val)
        lines.append(f"║  {label:<22} {val_str:>12} ║")
    lines.append("╚══════════════════════════════════════╝")
    return "\n".join(lines)


def format_analysis(analysis: Dict) -> str:
    """Format analysis results for display."""
    lines = [
        "╔══════════════════════════════════════════════╗",
        "║          Context Token Analysis              ║",
        "╠══════════════════════════════════════════════╣",
        f"║  Total Messages:          {analysis['total_messages']:>12}      ║",
        f"║  Total Tokens:            {analysis['total_tokens']:>12}      ║",
        f"║  Avg Tokens/Message:      {analysis['avg_tokens_per_message']:>12}      ║",
        "╠══════════════════════════════════════════════╣",
        "║  Role Breakdown:                             ║",
    ]
    for role, data in analysis["breakdown"].items():
        lines.append(
            f"║    {role:<14} {data['count']:>4} msgs  "
            f"{data['tokens']:>6} tok  {data['pct']:>5.1f}%   ║"
        )
        if data.get("important"):
            lines.append(f"║      └─ {data['important']} important messages          ║")
    lines.append("╚══════════════════════════════════════════════╝")
    return "\n".join(lines)


def cmd_compress(args):
    """Handle compress subcommand."""
    data = load_input(args.input)
    compressor = ContextCompressor(
        model=args.model,
        window_size=args.window,
        importance_threshold=args.threshold,
    )

    if isinstance(data, list):
        # OpenAI messages format
        result = compressor.compress_messages(
            data, target_ratio=args.ratio, strategy=args.strategy
        )
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result["messages"], f, indent=2, ensure_ascii=False)
            print(f"Compressed output written to: {args.output}")
        else:
            print(json.dumps(result["messages"], indent=2, ensure_ascii=False))
    elif isinstance(data, dict) and "messages" in data:
        result = compressor.compress_messages(
            data["messages"], target_ratio=args.ratio, strategy=args.strategy
        )
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result["messages"], f, indent=2, ensure_ascii=False)
        else:
            print(json.dumps(result["messages"], indent=2, ensure_ascii=False))
    elif isinstance(data, str):
        result = compressor.compress_text(data, ratio=args.ratio)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(result["text"])
        else:
            print(result["text"])
    else:
        print("Error: Unsupported input format", file=sys.stderr)
        sys.exit(1)

    if not args.quiet:
        print("\n" + format_stats(result["stats"]), file=sys.stderr)


def cmd_analyze(args):
    """Handle analyze subcommand."""
    data = load_input(args.input)
    compressor = ContextCompressor(model=args.model)

    if isinstance(data, list):
        messages = data
    elif isinstance(data, dict) and "messages" in data:
        messages = data["messages"]
    else:
        print("Error: analyze requires JSON messages format", file=sys.stderr)
        sys.exit(1)

    analysis = compressor.analyze(messages)
    if args.json:
        print(json.dumps(analysis, indent=2))
    else:
        print(format_analysis(analysis))


def cmd_stats(args):
    """Handle stats subcommand."""
    data = load_input(args.input)
    compressor = ContextCompressor(model=args.model)

    if isinstance(data, str):
        tokens = compressor.estimator.estimate(data)
        sentences = compressor.summarizer.split_sentences(data)
        score, cats = compressor.importance_filter.score_importance(data)
        print(f"Tokens (est):     {tokens}")
        print(f"Characters:       {len(data)}")
        print(f"Words:            {len(data.split())}")
        print(f"Sentences:        {len(sentences)}")
        print(f"Importance:       {score:.1f} ({', '.join(cats) if cats else 'normal'})")
    elif isinstance(data, (list, dict)):
        messages = data if isinstance(data, list) else data.get("messages", [])
        tokens = compressor.estimator.estimate_messages(messages)
        roles = Counter(m.get("role", "?") for m in messages)
        print(f"Messages:         {len(messages)}")
        print(f"Tokens (est):     {tokens}")
        print(f"Roles:            {dict(roles)}")
        print(f"Avg tok/msg:      {tokens // max(len(messages), 1)}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Context compression for LLM agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compress OpenAI messages
  python context_compressor.py compress messages.json --ratio 0.5

  # Analyze token usage
  python context_compressor.py analyze messages.json

  # Compress from stdin
  cat context.txt | python context_compressor.py compress - --strategy importance

  # Quick stats
  python context_compressor.py stats messages.json
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command")

    # compress
    p_compress = subparsers.add_parser("compress", help="Compress context")
    p_compress.add_argument("input", help="Input file or - for stdin")
    p_compress.add_argument("--ratio", type=float, default=0.5, help="Target compression ratio (default: 0.5)")
    p_compress.add_argument("--strategy", choices=["sliding_window", "importance", "hybrid"], default="hybrid", help="Compression strategy")
    p_compress.add_argument("--window", type=int, default=10, help="Sliding window size (default: 10)")
    p_compress.add_argument("--threshold", type=float, default=1.5, help="Importance threshold (default: 1.5)")
    p_compress.add_argument("--model", default="default", help="Model for token estimation")
    p_compress.add_argument("--output", "-o", help="Output file")
    p_compress.add_argument("--quiet", "-q", action="store_true", help="Suppress stats")
    p_compress.set_defaults(func=cmd_compress)

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="Analyze token usage")
    p_analyze.add_argument("input", help="Input file")
    p_analyze.add_argument("--model", default="default", help="Model for token estimation")
    p_analyze.add_argument("--json", action="store_true", help="Output as JSON")
    p_analyze.set_defaults(func=cmd_analyze)

    # stats
    p_stats = subparsers.add_parser("stats", help="Quick statistics")
    p_stats.add_argument("input", help="Input file")
    p_stats.add_argument("--model", default="default", help="Model for token estimation")
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
