"""
memory.py
Structured memory storage layer: episodic, semantic, procedural, self.

Design notes:
- Storage uses plain JSON (not SQLite) for this MVP. Good enough for
  hundreds/thousands of entries and easy to inspect by hand. If volume
  grows (tens of thousands of entries) or querying is needed later,
  switch to SQLite -- the interface in this file is deliberately shaped
  so that swap wouldn't require touching esma.py.
- Files are written with an "atomic write" (write to a temp file, then
  rename) so that if the program dies mid-save, the old memory.json
  doesn't get corrupted.
- total_interactions & total_reflections are stored INSIDE memory.json,
  not as local variables in the main loop. This matters: if counted in
  a local variable, the count resets every time the program restarts,
  even though the original spec wants reflection to happen "every N
  interactions" over the agent's whole lifetime, not per session.
"""

import json
import os
import tempfile
import difflib
from datetime import datetime, timezone

import config


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _default_memory():
    return {
        "meta": {
            "created_at": _now_iso(),
            "total_interactions": 0,
            "total_reflections": 0,
        },
        "episodic": [],    # {"id", "time", "kind", "desc"}
        "semantic": [],    # {"fact", "confidence"}
        "procedural": [],  # {"skill", "desc"}
        "self": [],        # {"belief", "confidence", "evidence", "origin", "first_seen", "last_reinforced"}
        "self_measured": {},  # stat_name -> {"value", "n_samples", "updated"} -- computed from logs, not LLM claims
    }


def init_memory():
    """Ensure the data directory & memory file exist. Return the loaded memory."""
    os.makedirs(config.DATA_DIR, exist_ok=True)
    if not os.path.exists(config.MEMORY_FILE):
        save_memory(_default_memory())
    return load_memory()


def load_memory():
    with open(config.MEMORY_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Safety net in case an older file is missing the "meta" field (light migration)
    if "meta" not in data:
        data["meta"] = _default_memory()["meta"]
    if "self_measured" not in data:
        data["self_measured"] = {}
    return data


def save_memory(memory):
    """Atomic write: write to a temp file in the same directory, then rename."""
    os.makedirs(config.DATA_DIR, exist_ok=True)
    dir_name = os.path.dirname(config.MEMORY_FILE)
    fd, tmp_path = tempfile.mkstemp(prefix=".memory_", suffix=".tmp", dir=dir_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(memory, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, config.MEMORY_FILE)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ============================================================
# EPISODIC
# ============================================================
def add_episodic(memory, desc, kind="conversation"):
    """
    kind: "conversation" | "sensation" | "reflection" | "system"
    Split by kind so it's easy later to filter during reflection
    (e.g. only read raw sensations, or only conversation turns).
    """
    entry = {
        "id": len(memory["episodic"]) + 1,
        "time": _now_iso(),
        "kind": kind,
        "desc": desc,
    }
    memory["episodic"].append(entry)
    if len(memory["episodic"]) > config.MAX_EPISODIC_ENTRIES:
        memory["episodic"] = memory["episodic"][-config.MAX_EPISODIC_ENTRIES:]
    save_memory(memory)
    return entry


def recent_episodic(memory, n=10, kind=None):
    items = memory["episodic"]
    if kind:
        items = [e for e in items if e["kind"] == kind]
    return items[-n:]


# ============================================================
# SEMANTIC
# ============================================================
def add_semantic(memory, fact, confidence=0.5):
    for item in memory["semantic"]:
        if item["fact"].strip().lower() == fact.strip().lower():
            item["confidence"] = min(1.0, item["confidence"] + 0.1)
            save_memory(memory)
            return item
    entry = {"fact": fact, "confidence": confidence}
    memory["semantic"].append(entry)
    save_memory(memory)
    return entry


# ============================================================
# PROCEDURAL
# ============================================================
def add_procedural(memory, skill, desc):
    for item in memory["procedural"]:
        if item["skill"].strip().lower() == skill.strip().lower():
            item["desc"] = desc
            save_memory(memory)
            return item
    entry = {"skill": skill, "desc": desc}
    memory["procedural"].append(entry)
    save_memory(memory)
    return entry


# ============================================================
# SELF
# ============================================================
def _similarity(a, b):
    return difflib.SequenceMatcher(None, a.strip().lower(), b.strip().lower()).ratio()


def add_self_belief(memory, belief, evidence="", confidence=0.5, origin="narrated"):
    """
    origin: "narrated" (the LLM wrote this itself during reflection -- can
    hallucinate; this is a record of what IT SAID about itself, not
    objective proof) or "measured" (computed from log statistics,
    independent of whether the LLM is being truthful).

    Deduplication is based on text similarity (not exact match), because
    the agent will very likely phrase "the same belief" slightly
    differently each time it reflects. With exact matching only, self
    memory would fill up with near-identical duplicates.
    """
    for item in memory["self"]:
        if _similarity(item["belief"], belief) >= config.SELF_BELIEF_MATCH_THRESHOLD:
            item["confidence"] = min(1.0, item["confidence"] + 0.1)
            item["last_reinforced"] = _now_iso()
            if evidence:
                item["evidence"] = (item.get("evidence", "") + "\n" + evidence).strip()
            save_memory(memory)
            return item
    entry = {
        "belief": belief,
        "confidence": confidence,
        "evidence": evidence,
        "origin": origin,
        "first_seen": _now_iso(),
        "last_reinforced": _now_iso(),
    }
    memory["self"].append(entry)
    save_memory(memory)
    return entry


def update_measured_stat(memory, key, value, n_samples=None):
    """Store a statistic computed directly from the logs (not from an LLM claim).
    Always overwritten (not averaged with the old value) because every call
    already recomputes it from the full relevant log."""
    memory["self_measured"][key] = {
        "value": value,
        "n_samples": n_samples,
        "updated": _now_iso(),
    }
    save_memory(memory)


def top_self_beliefs(memory, n=5):
    """Sort by confidence, return the strongest ones."""
    return sorted(memory["self"], key=lambda x: x["confidence"], reverse=True)[:n]


# ============================================================
# COUNTERS (persistent, not local variables in the main loop)
# ============================================================
def increment_interaction(memory):
    memory["meta"]["total_interactions"] += 1
    save_memory(memory)
    return memory["meta"]["total_interactions"]


def increment_reflection(memory):
    memory["meta"]["total_reflections"] += 1
    save_memory(memory)
    return memory["meta"]["total_reflections"]
