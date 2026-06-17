"""Modul llm.

Pemilih penyedia LLM (provider) terpusat agar mudah berganti antara Groq
dan Google Gemini tanpa mengubah kode pemanggil.

Pengaturan via environment variable (.env):
  LLM_PROVIDER   : "groq" (default) atau "gemini"
  GROQ_API_KEY   : kunci API Groq
  GEMINI_API_KEY : kunci API Google Gemini
  GEMINI_MODEL   : (opsional) override model utama Gemini

Karena Gemini menyediakan endpoint yang kompatibel dengan OpenAI, kedua
provider memakai antarmuka `client.chat.completions.create(...)` yang sama,
sehingga modul pemanggil (penguji, evaluasi) tidak perlu tahu provider-nya.
"""

import os
import time

# Endpoint Gemini yang kompatibel dengan API OpenAI.
_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Status HTTP yang dianggap sementara (transient) dan layak dicoba ulang:
# 408 timeout, 429 rate limit, 500/502/503 server sibuk, 529 overloaded.
_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 529}


def complete(client, **kwargs):
    """Memanggil chat.completions.create dengan retry pada error transient.

    Provider-agnostik (Groq/Gemini). Pada error sementara (server sibuk /
    rate limit / 503 high demand), mencoba ulang dengan backoff eksponensial.
    Error non-transient (mis. API key salah) langsung dilempar.
    """
    last_error = None
    for attempt in range(5):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as error:  # noqa: BLE001
            status = getattr(error, "status_code", None)
            if status is not None and status not in _TRANSIENT_STATUS:
                raise
            last_error = error
            time.sleep(min(2 ** attempt, 16))  # 1,2,4,8,16 detik
    raise last_error


def get_provider() -> str:
    """Mengembalikan nama provider aktif ('groq' atau 'gemini')."""
    return os.getenv("LLM_PROVIDER", "groq").strip().lower()


def get_client():
    """Membuat client LLM sesuai provider; None bila API key tidak ada.

    - groq   : memakai SDK Groq.
    - gemini : memakai SDK OpenAI yang diarahkan ke endpoint Gemini.
    """
    if get_provider() == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return None
        from openai import OpenAI
        return OpenAI(api_key=api_key, base_url=_GEMINI_BASE_URL)

    # Default: Groq.
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    from groq import Groq
    return Groq(api_key=api_key)


def get_model() -> str:
    """Model utama (untuk persona penguji & QA)."""
    if get_provider() == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return "llama-3.3-70b-versatile"


def get_gen_model() -> str:
    """Model ringan untuk tugas sederhana (mis. membuat soal evaluasi)."""
    if get_provider() == "gemini":
        return "gemini-2.0-flash"
    return "llama-3.1-8b-instant"


def missing_key_message() -> str:
    """Pesan error yang sesuai provider bila API key belum diisi."""
    if get_provider() == "gemini":
        return ("GEMINI_API_KEY tidak ditemukan. Dapatkan di "
                "https://aistudio.google.com/apikey lalu isi di file .env.")
    return ("GROQ_API_KEY tidak ditemukan. Salin .env.example menjadi .env "
            "dan isi API key Anda.")
