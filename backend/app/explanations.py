"""Optional Groq selection among pre-approved, grounded explanation variants.

No generated free-form model text is ever shown. Ranking and prerequisites are
computed before this helper is called and this function cannot modify them.
"""
from __future__ import annotations

import json
import os


def approved_explanations(item: dict) -> dict[str, str]:
    """All candidate sentences are built only from trusted catalog/ranking facts."""
    fallback = item["explanation"]
    title = item["title"]
    skills = ", ".join(item.get("skills") or []) or "the listed skills"
    prerequisites_pass = item.get("ranking_details", {}).get("prerequisites_satisfied") is True
    # Never imply approval or skill mastery when the prerequisite check is unknown.
    options = {"A": fallback}
    if prerequisites_pass:
        options["B"] = f"{title} builds {skills}. All listed prerequisites are satisfied."
        options["C"] = f"Explore {title} to develop {skills}; required prerequisites have been checked."
    return options


def optional_groq_explanation(item: dict) -> str:
    """Groq chooses an ID, never arbitrary wording; default is always safe text."""
    options = approved_explanations(item)
    fallback = options["A"]
    if not os.getenv("GROQ_API_KEY"):
        return fallback
    try:
        from groq import Groq
        client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=6, max_retries=0)
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            messages=[
                {"role": "system", "content":
                 "Choose exactly one option ID (A, B, or C) from the supplied JSON. "
                 "Return only that single uppercase letter, with no other text."},
                {"role": "user", "content": json.dumps(options, ensure_ascii=False)},
            ],
            temperature=0,
            max_completion_tokens=8,
        )
        choice_id = (response.choices[0].message.content or "").strip()
        return options.get(choice_id, fallback)
    except Exception:
        # Best-effort optional network operation; fail closed to known text.
        return fallback
