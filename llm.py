"""
llm.py
Thin client for Ollama. Deliberately not using a big framework
(langchain etc.) -- this only needs one HTTP endpoint, no reason to add
a heavy dependency for that.
"""

import random
import requests

import config


class LLMError(Exception):
    """Raised when Ollama can't be reached / fails to respond."""


_MOCK_MODE = False

# Kept in Indonesian on purpose -- these stand in for what the agent
# might say, matching the actual chat language used elsewhere in the
# experiment (see sensors.py's note on this same choice).
_MOCK_RESPONSES = [
    "...ada yang bergerak. Aku tidak tahu apa itu. Aku diam dulu.",
    "Rasanya seperti ada dua hal terjadi bersamaan. Satu ringan, satu berat. Aku belum mengerti.",
    "Aku mendengar sesuatu, lalu berhenti. Aku menunggu lagi.",
    "Kenapa ini terasa familiar? Aku tidak punya jawaban, tapi pertanyaannya tidak hilang.",
]


def set_mock_mode(enabled: bool):
    """Used by esma.py when run with --mock, for testing without Ollama."""
    global _MOCK_MODE
    _MOCK_MODE = enabled


def is_mock_mode():
    return _MOCK_MODE


def call_llm(prompt, max_tokens=500, temperature=0.8, raw=None):
    if _MOCK_MODE:
        return random.choice(_MOCK_RESPONSES)

    if raw is None:
        raw = config.OLLAMA_RAW_MODE

    payload = {
        "model": config.MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "raw": raw,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    try:
        resp = requests.post(config.OLLAMA_URL, json=payload, timeout=config.REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip()
    except requests.exceptions.ConnectionError as e:
        raise LLMError(
            f"Can't reach Ollama at {config.OLLAMA_URL}. "
            f"Make sure you've run 'ollama serve' and pulled the model "
            f"('ollama pull {config.MODEL_NAME}')."
        ) from e
    except requests.exceptions.Timeout as e:
        raise LLMError(
            f"Ollama didn't respond within {config.REQUEST_TIMEOUT} seconds. "
            f"A large model on a small GPU can genuinely be slow -- try raising "
            f"REQUEST_TIMEOUT in config.py, or use a smaller model."
        ) from e
    except Exception as e:
        raise LLMError(f"Failed to call Ollama: {e}") from e
