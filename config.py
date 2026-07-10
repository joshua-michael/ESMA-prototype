"""
config.py
All constants in one place, so tuning doesn't require touching the logic.
"""

import os

# ============================================================
# LLM (Ollama)
# ============================================================
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.1:8b"     # switch to "qwen3:8b" if you want
REQUEST_TIMEOUT = 120           # seconds -- an 8B model on a small CPU/GPU can be slow
CONTEXT_CHAR_LIMIT = 12000      # rough character budget for the context we send

# raw=True -> the prompt is sent EXACTLY AS WRITTEN to the model, with no
# official chat template from the Ollama Modelfile applied. This is the
# default on purpose: some Ollama Modelfiles inject a default SYSTEM
# prompt (sometimes something like "you are a helpful assistant") that
# can contaminate the experiment without you noticing. Consequence:
# format adherence is a bit looser (the model doesn't always "know" this
# is a chat session). To check a model's Modelfile: run
# `ollama show <model_name> --modelfile` in the terminal.
OLLAMA_RAW_MODE = True

# ============================================================
# Data paths
# ============================================================
# config.py now lives directly at the project root (flat structure, no
# more nested esma/esma/ folder) -- so a single dirname() is enough.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MEMORY_FILE = os.path.join(DATA_DIR, "memory.json")
CHAT_LOG_FILE = os.path.join(DATA_DIR, "chat_log.txt")

# ============================================================
# Reflection
# ============================================================
REFLECTION_INTERVAL = 6         # automatic reflection every N turns
MAX_EPISODIC_FOR_REFLECTION = 12  # how many recent events get read during reflection

# ============================================================
# Memory
# ============================================================
MAX_EPISODIC_ENTRIES = 300      # cap so the file doesn't grow without bound
SELF_BELIEF_MATCH_THRESHOLD = 0.72  # minimum text similarity to count as "the same belief"

# ============================================================
# Ambient sensation
# ============================================================
# Minimum interval between raw sensor reads (seconds), so we don't hammer
# the CPU every single turn if the user types fast.
SENSOR_MIN_INTERVAL_SEC = 2.0

# ============================================================
# Presence (background thread -- stays "there" even when not spoken to)
# ============================================================
PRESENCE_CHECK_INTERVAL_SEC = 30            # how often the thread checks whether it's tick time
AMBIENT_TICK_INTERVAL_SEC = 300             # 5 min -- cheap (just reads psutil), fine to run often
SPONTANEOUS_REFLECTION_INTERVAL_SEC = 7200  # 2 hours -- THIS CALLS THE REAL LLM, meaning it
                                             # genuinely uses your laptop's CPU/GPU in the
                                             # background for as long as this process stays open.
                                             # If your laptop gets sluggish / battery drains fast
                                             # while ESMA is left open, RAISE this number --
                                             # don't lower it.
