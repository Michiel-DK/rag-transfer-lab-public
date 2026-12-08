"""Lane mtrag-turns: one query string per conversation turn, per arm (``predictions/mtrag-turns.md``).

Arms:
- ``lastturn``, ``questions``, ``rewrite-mixtral``: the released MTRAG query files, verbatim (``TurnsCorpus.released``).
- ``history``: user and agent turns up to the asked turn, ``|speaker|: text`` lines joined by ``\\n`` (the format of
  MTRAG's ``scripts/conversations2retrieval.py -t 0``), cut from the LEFT to its last ``HISTORY_WORDPIECES`` MiniLM
  word pieces, the cut moved forward to a word start. MiniLM truncates from the right at 256 pieces, which would
  drop the question being asked; 254 + [CLS] + [SEP] = 256. Every retriever gets the same string.
- ``rewrite-claude``: MTRAG Fig. 5 sent to Haiku 5.5 through ``claude -p``, one call per task, cached to
  ``results/<mtrag|mtragun>/rewrite-claude.json`` and pinned by sha256. Scored as ``|user|: `` + the reworded
  version so the speaker tag matches the released files. A task whose calls all fail falls back to ``lastturn``.

No model call happens outside ``build_rewrites``; ``ragexp check`` reads the cached file only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .data import Task, TurnsCorpus, user_tag

VARIANTS = ("lastturn", "questions", "history", "rewrite-mixtral", "rewrite-claude")
HISTORY_WORDPIECES = 254
TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"

# MTRAG paper (arXiv 2501.03468), Figure 5, verbatim (transcribed from the embedded figure, 2026-11-17).
FIG5_PROMPT = (
    "Given the following conversation, please reword the final utterance from the user into a single utterance "
    "that does not need the history to understand the user's intent. Output in proper JSON format indicating the "
    "\"class\" (standalone or non-standalone) and the \"reworded version\" of the last utterance. Use this format: "
    "{\"class\": \"type of last utterance\", \"reworded version\": \"the last utterance rewritten into a standalone "
    "question, IF NEEDED\"}.\n\n"
    "In your rewording of the last utterance, do not do any unnecessary rephrasing or introduction of new terms or "
    "concepts that were not mentioned in the prior part of the conversation. Be minimal, by staying as close as "
    "possible to the shape and meaning of the last user utterance. If the last user utterance is already clear and "
    "standalone, the reworded version should be THE SAME as the last user utterance, and the class should be "
    "'standalone'.\n\n"
    "{{conversation}}\n"
    "ASSISTANT:"
)
SYSTEM = "You rewrite conversational search queries. Reply with the JSON object only."


def history_text(task: Task) -> str:
    """The full, untruncated history: ``conversations2retrieval.py -t 0`` line format."""
    return "\n".join(f"|{speaker}|: {text}" for speaker, text in task.messages)


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER)


def left_truncate(text: str, max_pieces: int = HISTORY_WORDPIECES, tokenizer=None) -> str:
    """Keep the last ``max_pieces`` word pieces of ``text``; never start inside a ``##`` continuation piece."""
    tok = tokenizer or _tokenizer()
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if len(ids) <= max_pieces:
        return text
    pieces = tok.convert_ids_to_tokens(ids)
    i = len(ids) - max_pieces
    while i < len(ids) and pieces[i].startswith("##"):
        i += 1
    out = text[offsets[i][0]:]
    assert len(tok(out, add_special_tokens=False)["input_ids"]) <= max_pieces, "left_truncate overshot"
    return out


def render_prompt(task: Task) -> str:
    return FIG5_PROMPT.replace("{{conversation}}", history_text(task))


_OBJ = re.compile(r"\{.*?\}", re.DOTALL)


def parse_rewrite(reply: str) -> Optional[Tuple[str, Optional[str]]]:
    """First ``{...}`` JSON object in the reply -> (reworded version, class), or None when unusable."""
    for m in _OBJ.finditer(reply or ""):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("reworded version"), str):
            text = " ".join(obj["reworded version"].split())
            if text:
                cls = obj.get("class")
                return text, (str(cls) if cls is not None else None)
    return None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rewrites_file(corpus_name: str) -> Path:
    """``results/mtrag/rewrite-claude.json`` for ``mtrag/*``, ``results/mtragun/...`` for ``mtragun/*``."""
    from . import paths

    family = corpus_name.split("/")[0]
    # One file per family, shared by its domains, always the committed one (also under RAGEXP_RESULTS).
    root = paths._CHECKOUT if paths._CHECKOUT is not None else Path.cwd()
    return root / "results" / family / "rewrite-claude.json"


def load_rewrites(path: Path, sha256: str) -> Dict[str, Optional[dict]]:
    got = sha256_file(path)
    if got != sha256:
        raise ValueError(f"{path} sha256 {got} != pinned {sha256}: the rewrite file changed")
    return json.loads(Path(path).read_text())["rewrites"]


def variant_texts(corpus: TurnsCorpus, variant: str, rewrites_sha256: str = "",
                  rewrites_path: Optional[Path] = None) -> Dict[str, str]:
    """query_id -> the arm's query string, for every query of ``corpus``."""
    qids = [q.query_id for q in corpus.queries]
    if variant in ("lastturn", "questions", "rewrite-mixtral"):
        if variant not in corpus.released:
            raise ValueError(f"{corpus.name} has no released {variant!r} file")
        return {q: corpus.released[variant][q] for q in qids}
    if variant == "history":
        return {q: left_truncate(history_text(corpus.tasks[q])) for q in qids}
    if variant == "rewrite-claude":
        if not rewrites_sha256:
            raise ValueError("rewrite-claude needs --param rewrites_sha256=<hex> of the rewrite file")
        rw = load_rewrites(rewrites_path or rewrites_file(corpus.name), rewrites_sha256)
        missing = [q for q in qids if q not in rw]
        if missing:
            raise ValueError(f"{len(missing)} tasks have no rewrite entry, e.g. {missing[0]}")
        last = corpus.released["lastturn"]
        return {q: (user_tag(rw[q]["reworded"]) if rw[q] else last[q]) for q in qids}
    raise ValueError(f"unknown variant {variant!r}; known: {', '.join(VARIANTS)}")


# ── generation (the only place a model is called) ─────────────────────────


class ClaudeCLIRewriter:
    """One ``claude -p`` call -> (reply text, record of model, tokens and list-price cost)."""

    def __init__(self, model: str = "claude-haiku-5-5", timeout: int = 300):
        self.model = model
        self.timeout = timeout
        self._cwd = tempfile.mkdtemp(prefix="ragexp-mtrag-rewrite-")  # empty: no CLAUDE.md, no settings

    def reply(self, prompt: str) -> Tuple[str, dict]:
        proc = subprocess.run(
            ["claude", "-p", prompt, "--model", self.model, "--output-format", "json",
             "--system-prompt", SYSTEM, "--tools", "", "--strict-mcp-config",
             "--setting-sources", "", "--no-session-persistence"],
            capture_output=True, text=True, timeout=self.timeout, cwd=self._cwd,
            env={**os.environ, "MAX_THINKING_TOKENS": "0"},
        )
        if proc.returncode != 0:
            raise RuntimeError(f"claude -p failed: {proc.stderr[:500]}")
        out = json.loads(proc.stdout)
        if out.get("is_error"):
            raise RuntimeError(f"claude -p error: {str(out.get('result'))[:500]}")
        u = out.get("usage") or {}
        record = {
            "model": ",".join(sorted(out.get("modelUsage") or {})) or "unknown",
            "input_tokens": u.get("input_tokens", 0),
            "cache_creation_input_tokens": u.get("cache_creation_input_tokens", 0),
            "cache_read_input_tokens": u.get("cache_read_input_tokens", 0),
            "output_tokens": u.get("output_tokens", 0),
            "thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0),
            "cost_usd": float(out.get("total_cost_usd") or 0.0),
        }
        return str(out.get("result") or ""), record


class BudgetExceeded(RuntimeError):
    """The next call could cross the cost ceiling; the lane HOLDs."""


def build_rewrites(tasks: Sequence[Tuple[str, Task]], rewriter, path: Path, ceiling_usd: float = 2.0,
                   spent_elsewhere_usd: float = 0.0, retries: int = 2, verbose: bool = True) -> dict:
    """One Fig. 5 rewrite per (task_id, task) not yet in ``path``. Sequential, checkpointed after every task.

    Every call that returns counts toward the ceiling, parse failures included; ``spent_elsewhere_usd`` adds the
    other rewrite file's spend (one ceiling across MTRAG and MTRAG-UN). Before each call the guard needs
    spent + 3 x (the costliest call so far) under the ceiling, else it saves and raises ``BudgetExceeded``.
    A task whose 1 + ``retries`` attempts all fail is stored as ``None`` (scored as its ``lastturn``).
    Stored tasks, ``None`` included, are never re-run.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {
        "meta": {"prompt": FIG5_PROMPT, "system": SYSTEM, "model_alias": getattr(rewriter, "model", None),
                 "route": "claude -p, subscription auth, --tools '' --strict-mcp-config --setting-sources '', "
                          "empty cwd, MAX_THINKING_TOKENS=0",
                 "parse": "first {...} JSON object, key 'reworded version'; 2 retries; fallback lastturn"},
        "rewrites": {}, "attempts": 0, "spent_usd": 0.0, "max_call_usd": 0.0,
    }

    def save():
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False))
        tmp.rename(path)

    for i, (qid, task) in enumerate(tasks):
        if qid in data["rewrites"]:
            continue
        result = None
        calls: List[dict] = []
        for _ in range(1 + retries):
            if spent_elsewhere_usd + data["spent_usd"] + 3 * max(data["max_call_usd"], 0.001) > ceiling_usd:
                save()
                raise BudgetExceeded(f"spent ${data['spent_usd'] + spent_elsewhere_usd:.4f}; next call could cross ${ceiling_usd}")
            data["attempts"] += 1
            try:
                reply, rec = rewriter.reply(render_prompt(task))
            except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                calls.append({"error": str(e)[:300]})
                continue
            data["spent_usd"] += rec["cost_usd"]
            data["max_call_usd"] = max(data["max_call_usd"], rec["cost_usd"])
            rec["reply"] = reply
            calls.append(rec)
            parsed = parse_rewrite(reply)
            if parsed:
                result = {"reworded": parsed[0], "class": parsed[1], "calls": calls}
                break
        data["rewrites"][qid] = result if result else None
        if not result:
            data.setdefault("failed", {})[qid] = calls
        save()
        if verbose and (i % 25 == 0 or i == len(tasks) - 1):
            print(f"[{i + 1}/{len(tasks)}] spent ${data['spent_usd']:.4f}", flush=True)
    return data


__all__ = ["VARIANTS", "HISTORY_WORDPIECES", "FIG5_PROMPT", "SYSTEM", "history_text", "left_truncate", "render_prompt",
           "parse_rewrite", "rewrites_file", "load_rewrites", "variant_texts", "ClaudeCLIRewriter", "BudgetExceeded",
           "build_rewrites"]
