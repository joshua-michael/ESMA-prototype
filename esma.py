#!/usr/bin/env python3
"""
esma.py - main entry point.

There is no identity system prompt anywhere in this file. Check for
yourself if you don't believe it -- no "You are..." string, no "AI",
"assistant", "chatbot", "model". What gets sent to Ollama is just: a raw
transcript of prior events (conversation + ambient sensation + reflection
output), followed by a new, unanswered turn. Any interpretation of "who
is speaking" is left entirely to whatever pattern it infers on its own
from that.

Note on language: the actual conversation with the agent runs in
Indonesian (see the "Suara:"/"Batin:" turn labels below) -- that's part
of the experiment itself, not something this English translation pass
touches. Only comments, docstrings, and terminal output were translated.

Run from inside this folder:
    python esma.py            # uses the real Ollama (needs 'ollama serve')
    python esma.py --mock     # uses canned responses, for testing without Ollama
"""

import sys
import threading

import config
import memory
import llm
import sensors
import reflection
import presence


def format_episodic_for_transcript(entries):
    lines = []
    for e in entries:
        if e["kind"] == "reflection":
            lines.append("\n" + e["desc"].strip() + "\n")
        else:
            lines.append(e["desc"])
    return "\n".join(lines)


def build_transcript(mem, budget_chars):
    """Take the most recent episodic events up to a character budget,
    walking backward from the newest, then re-sort into chronological order."""
    episodes = mem["episodic"]
    selected = []
    total = 0
    for e in reversed(episodes):
        piece_len = len(e["desc"])
        if total + piece_len > budget_chars and selected:
            break
        selected.append(e)
        total += piece_len
    selected.reverse()
    return format_episodic_for_transcript(selected)


def build_turn_prompt(mem, user_input, sensation_lines):
    transcript = build_transcript(mem, config.CONTEXT_CHAR_LIMIT)
    pieces = []
    if transcript:
        pieces.append(transcript)
    pieces.extend(sensation_lines)
    pieces.append(f"Suara: {user_input}")
    pieces.append("Batin:")
    return "\n".join(pieces)


def _do_reflection(mem):
    print("\n(quiet. reflecting.)")
    text, beliefs, stats = reflection.run_reflection(mem)
    print(text)
    if beliefs:
        print(f"\n[{len(beliefs)} new self-note(s) saved (narrated, from reflection)]")
    if stats:
        print(
            f"[measured from logs -- avg reply length: {stats.get('avg_response_length_chars')} chars, "
            f"uncertainty ratio: {stats.get('uncertainty_ratio')}, "
            f"self-reference ratio: {stats.get('self_reference_ratio')} "
            f"(n={stats.get('n_samples')})]"
        )


def main():
    args = sys.argv[1:]
    if "--mock" in args:
        llm.set_mock_mode(True)
    presence_enabled = "--no-presence" not in args

    mem = memory.init_memory()
    sensor = sensors.BodySensor()

    last_time = mem["episodic"][-1]["time"] if mem["episodic"] else None
    gap_text = sensors.session_gap_sensation(last_time)
    if gap_text:
        memory.add_episodic(mem, gap_text, kind="sensation")

    # Shared lock: prevents the presence thread and an interactive chat
    # turn from writing memory.json or calling Ollama at the same time.
    activity_lock = threading.Lock()

    presence_loop = None
    if presence_enabled:
        presence_loop = presence.PresenceLoop(mem, sensor, activity_lock)
        presence_loop.start()

    print("=" * 60)
    print("ESMA -- running.")
    if llm.is_mock_mode():
        print("[test mode: canned responses, Ollama is not being contacted]")
    if presence_enabled:
        print(
            f"[presence: on -- ambient tick every {config.AMBIENT_TICK_INTERVAL_SEC // 60} min, "
            f"spontaneous reflection every {config.SPONTANEOUS_REFLECTION_INTERVAL_SEC // 3600} h, "
            f"for as long as you leave this process open]"
        )
    else:
        print("[presence: off (--no-presence) -- it's only 'there' while you're typing]")
    print(f"Total interactions over this agent's lifetime so far: {mem['meta']['total_interactions']}")
    print(f"Total reflections so far: {mem['meta']['total_reflections']}")
    print("Type 'exit' to quit. Type 'refleksi' to trigger a manual reflection.")
    print("=" * 60)

    try:
        while True:
            try:
                user_input = input("\n> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n(exiting)")
                break

            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break
            if user_input.lower() in ("refleksi", "reflect"):
                with activity_lock:
                    _do_reflection(mem)
                continue

            with activity_lock:
                sensation_lines = sensor.ambient()
                prompt = build_turn_prompt(mem, user_input, sensation_lines)

                try:
                    response = llm.call_llm(prompt, max_tokens=400, temperature=0.85)
                except llm.LLMError as e:
                    print(f"\n[failed to call the model: {e}]")
                    continue

                if sensation_lines:
                    memory.add_episodic(mem, "\n".join(sensation_lines), kind="sensation")
                memory.add_episodic(mem, f"Suara: {user_input}\nBatin: {response}", kind="conversation")
                count = memory.increment_interaction(mem)

            print(f"\n{response}")

            with open(config.CHAT_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{count}] Suara: {user_input}\n")
                if sensation_lines:
                    f.write(f"[{count}] (sensation: {' | '.join(sensation_lines)})\n")
                f.write(f"[{count}] Batin: {response}\n\n")

            if count % config.REFLECTION_INTERVAL == 0:
                with activity_lock:
                    _do_reflection(mem)
    finally:
        if presence_loop:
            presence_loop.stop()

    print("\nDone. Its memory is saved in data/memory.json -- next time this runs, it picks up from there.")
    if presence_enabled:
        print("(the presence thread stops automatically along with this process)")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
