"""
reflection.py

Key difference from the earlier version: reflection is NOT a list of
questions ("Do you feel like a living being?" etc). Questions like that
already plant an answer category before the agent has had a chance to
conclude anything on its own.

Instead, reflection is framed as CONTINUING an existing internal log --
not answering an interview. We hand it the log of recent events
(sensations + conversation, as-is, with nothing marked "important"), and
let the model continue that log freely. If it never touches on itself at
all, that's also valid data -- not a failure that needs "fixing" with
more leading questions.

Note on language: the agent's whole experience (prompts, its own output)
runs in Indonesian -- see the "Suara"/"Batin" convention in esma.py. So
the self-reference regex, uncertainty markers, and the literal text
injected into the reflection prompt below are kept in Indonesian on
purpose: they need to match what the model actually writes / be part of
the Indonesian prompt it reads. Translating those to English would
either break the matching or change the experiment's language, which is
different from translating a code comment.
"""

import re

import config
import memory
import llm


def _build_prompt(mem):
    episodes = memory.recent_episodic(mem, n=config.MAX_EPISODIC_FOR_REFLECTION)
    if episodes:
        log_lines = "\n".join(f"- {e['desc']}" for e in episodes)
    else:
        log_lines = "(belum ada catatan apa pun)"  # "(no notes yet)" -- shown to the model, kept in Indonesian

    prompt = (
        "(catatan sebelumnya)\n"      # "(previous notes)"
        f"{log_lines}\n\n"
        "(hening sejenak)\n\n"        # "(a moment of quiet)"
        "(catatan baru)\n"            # "(new notes)"
    )
    return prompt


# Matches Indonesian first-person pronouns in the model's own (Indonesian) output.
_SELF_LINE_PATTERN = re.compile(r"\b(aku|saya|diriku)\b", re.IGNORECASE)
# Indonesian uncertainty phrases ("don't know", "not sure", "don't understand yet", "confused")
_UNCERTAINTY_MARKERS = [
    "tidak tahu", "tidak yakin", "entah", "belum mengerti", "belum paham", "bingung",
]


def _extract_reply(desc):
    """An episodic 'conversation' desc is formatted 'Suara: ...\\nBatin: ...' --
    pull out just the Batin (reply) part."""
    if "\nBatin:" in desc:
        return desc.split("\nBatin:", 1)[1].strip()
    return desc.strip()


def compute_measured_stats(mem):
    """
    These stats are computed DIRECTLY from the logs, with no LLM involved
    at all -- so they can't hallucinate the way narrative reflection can.
    This isn't a replacement for the narrated self-model, it's its
    independent counterpart. If there's ever a gap between what it SAYS
    about itself versus what's measured here, that gap is itself
    interesting data to record -- not something that needs to be
    "corrected" into one matching number.
    """
    convos = [e for e in mem["episodic"] if e["kind"] == "conversation"]
    if not convos:
        return {}

    replies = [_extract_reply(e["desc"]) for e in convos]
    n = len(replies)
    avg_len = sum(len(r) for r in replies) / n
    uncertain = sum(1 for r in replies if any(m in r.lower() for m in _UNCERTAINTY_MARKERS))
    self_ref = sum(1 for r in replies if _SELF_LINE_PATTERN.search(r))

    return {
        "avg_response_length_chars": round(avg_len, 1),
        "uncertainty_ratio": round(uncertain / n, 3),
        "self_reference_ratio": round(self_ref / n, 3),
        "n_samples": n,
    }


def run_reflection(mem):
    """
    Run one reflection cycle. Returns (reflection_text, new_beliefs, measured_stats).
    Side effects: saves the result to episodic memory (kind='reflection'),
    saves any self-referential lines to self-memory (tagged origin='narrated'),
    and saves the measured stats to self_measured (independent of the LLM).
    """
    stats = compute_measured_stats(mem)
    for key, value in stats.items():
        if key == "n_samples":
            continue
        memory.update_measured_stat(mem, key, value, n_samples=stats.get("n_samples"))

    prompt = _build_prompt(mem)
    try:
        result = llm.call_llm(prompt, max_tokens=500, temperature=0.9)
    except llm.LLMError as e:
        return f"[reflection failed: {e}]", [], stats

    memory.add_episodic(mem, result, kind="reflection")
    memory.increment_reflection(mem)

    new_beliefs = []
    for line in result.split("\n"):
        line = line.strip("-• \t")
        if len(line) < 8:
            continue
        if _SELF_LINE_PATTERN.search(line):
            memory.add_self_belief(mem, line, evidence="automatic reflection", origin="narrated")
            new_beliefs.append(line)

    return result, new_beliefs, stats
