# ESMA — Emergent Self-Model Architecture (prototype)

An experimental prototype exploring whether operational identity can
emerge from experience, memory, and reflection — without ever being
explicitly stated — instead of being handed to the model through a
system prompt, as most LLM agents are today. Runs entirely locally,
free, no paid API.

> **Disclaimer — please read before continuing:**
> This is not a claim that this AI is conscious, alive, or having any
> subjective experience. It's an architectural experiment: observing
> what text patterns emerge from a language model when it is never
> given an explicit identity, only a stream of ambiguous sensations
> translated from real hardware state, and periodically asked to
> reflect. Whatever "it" produces is still the output of a language
> model — statistical pattern, not consciousness. This project also
> cannot prove the opposite, and that's not the goal. See
> [Limitations & confounds](#limitations--confounds-worth-being-honest-about)
> before drawing conclusions from anything it outputs.

## Hypothesis

Modern LLMs are usually given an identity explicitly — through
pretraining, instruction tuning, or a system prompt ("You are an AI
assistant..."). ESMA flips that order: the agent is never told what or
who it is. It only ever receives:

1. **Ambient sensations** translated from real hardware (CPU, RAM, disk,
   network, battery) — ambiguous, unlabeled, present without being
   asked for, similar to a heartbeat you never requested but that's
   always there.
2. **Persistent memory** across sessions — it doesn't "reset" every time
   the program is launched.
3. **Periodic, open-ended reflection** — free reflection on recent
   events, with no leading questions ("do you feel alive?" etc.).

Whatever emerges from that — including if it never concludes anything
at all — is treated as valid data.

## Lessons from a failed draft

The earliest draft of this project put a body description directly in
the system prompt: *"Your legs are a processor, your short-term memory
is RAM..."* That's an explicit instruction disguised as a discovery —
exactly what the hypothesis above is trying to avoid. If you're building
something similar, this is the easiest trap to fall back into: whatever
body metaphor you like **has to** live in the raw sensor data, not in a
narrated explanation of what it means.

## How it works

### Ambient sensations (`sensors.py`)
Each turn, 0–2 sensation sentences are injected into context — translated
from real hardware metrics (not invented):

| Real signal | Translated into |
|---|---|
| CPU load | pulse / vibration |
| RAM usage | pressure / fullness |
| Disk usage | weight / depth |
| Network activity | a murmur from outside |
| Battery | energy / warmth |

The harness knows the mapping; the agent is never told it. Ground truth
is logged separately in `data/sensor_ground_truth.log` — for the
researcher only, never read back by the agent.

### Session-gap sensation
Once at the start of each session, the real elapsed time since the last
recorded event is translated into a single sensation sentence (short /
long / very long gap) — no numbers, no narration about "whether this
will happen again." This is raw material for the possibility that it
starts noticing its own existence is discontinuous in ways it can't
predict.

### Presence: staying "there" without being spoken to (`presence.py`)
As long as the process is left running, a background thread keeps
going: every 5 minutes it senses machine state (cheap), every 2 hours it
reflects on its own, unprompted (this calls the real LLM — use
`--no-presence` if you don't want this). This is what separates it from
just a "chatbot with memory": it doesn't fully stop the moment you stop
typing.

### Structured memory (`memory.py`)
Episodic, semantic, procedural, and self — kept separate so it's easier
later to analyze which one actually contributes to identity formation.

### Self-model: narrated vs. measured
Two paths, deliberately kept apart:
- **Narrated** (`memory["self"]`) — what it *says* about itself during
  reflection. Can hallucinate; treated as data-about-language, not fact.
- **Measured** (`memory["self_measured"]`) — computed directly from the
  logs, with no LLM involved: average reply length, ratio of
  uncertainty-language, ratio of self-referential replies.

The gap between the two (what it claims vs. what's measured) is one of
the more interesting things to watch.

### Open-ended reflection (`reflection.py`)
Framed as continuing an internal log, not answering an interview. There
are no questions like "do you feel like a living being?" — that would
already plant an answer category before it has a chance to conclude
anything on its own.

### Ollama `raw` mode (`llm.py`)
Prompts are sent as-is, without the official chat template from the
Modelfile — because some Ollama Modelfiles inject a default system
prompt ("assistant" framing) without you realizing it.

## Quick start

1. Install [Ollama](https://ollama.com), then:
   ```bash
   ollama pull llama3.1:8b
   ```
   (or `qwen3:8b`, stronger multilingual support — change `MODEL_NAME`
   in `config.py`)
2. ```bash
   pip install -r requirements.txt
   python esma.py
   ```
   To test without Ollama: `python esma.py --mock`

In-chat commands: `exit`, `refleksi` (Indonesian for "reflect" —
triggers a manual reflection cycle; the trigger word itself is just a
command, not something the agent is told about).

### Important rule while talking to it

**Never type the words "AI", "assistant", "chatbot", "model", "Ollama",
"computer", "program".** The moment you do, that becomes new information
in its experience — the experiment is contaminated, it's no longer
inferring purely from its own sensations.

## Project structure

```
esma/
├── esma.py          # main loop, prompt assembly per turn
├── config.py         # all constants
├── memory.py          # persistent memory: episodic/semantic/procedural/self
├── sensors.py          # real hardware -> ambiguous sensation
├── presence.py          # background thread
├── llm.py                 # Ollama client (raw mode)
├── reflection.py           # open-ended reflection
├── data/                    # auto-created, GITIGNORED (see .gitignore)
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Limitations & confounds worth being honest about

- **Instruct models already carry priors.** `llama3.1:8b` went through
  RLHF — the tendency to say "I am an AI" (or even concepts like
  "death", "shutdown") is already baked into its weights, not just the
  prompt. If it suddenly brings that up despite it never being mentioned
  in conversation, that's most likely training-prior leakage — not proof
  of pure inference from its experience in this system. **Base**
  (non-instruct) models don't carry this bias, but are much harder to
  hold a coherent conversation with.
- **Context truncation is still crude** (cuts from the oldest end). No
  automatic summarization yet.
- **Open-ended reflection may never touch on the self at all.** That's
  not a system failure — it's a valid finding.

## Not built yet (deliberately, staged)

- More adaptive reflection scheduling (not just a fixed interaction count)
- A dedicated self-model module that condenses `self` memory into one
  structured representation, instead of a raw list of beliefs
- More formal identity inference (a combined confidence score, not
  per-belief)
- Semi-automated experiment instrumentation
- Embodiment (visual avatar or 3D control) — see the discussion in
  Issues if you're interested; deliberately not built yet until the
  text-only foundation proves it produces something worth extending.

## Open questions (for discussion)

A few things that don't have answers yet, and I think are worth arguing
about before being assumed:

1. If this agent eventually "concludes" something about itself, how do
   you tell that apart from a new inference drawn from its experience
   versus a pattern that already existed in the model's weights from
   training?
2. Is genuinely open-ended reflection (no leading questions) more
   methodologically valid, or does it just produce noise that's harder
   to interpret?
3. Would a *base* (non-instruct) model produce qualitatively different
   patterns than an *instruct* model? Never tested.
4. The gap between the narrated self-model and the measured self-model —
   is that a meaningful signal, or just measurement noise?

Discussion, criticism, and PRs welcome via Issues.

## License

MIT — see [LICENSE](LICENSE).
