"""Look up the coaching text for a template id."""
from functools import lru_cache
from pathlib import Path

from .code_coaching_templates import CODE_COACHING_TEMPLATES
from .policy import load_templates

_TEMPLATE_FILE = Path(__file__).resolve().parents[2] / "rts_templates.json"


@lru_cache(maxsize=1)
def _math_templates():
    return load_templates(_TEMPLATE_FILE)


def instruction_text(template_id: str) -> str:
    """Return the text for a template id, or the input itself if it is not an id."""
    if template_id in CODE_COACHING_TEMPLATES:
        return CODE_COACHING_TEMPLATES[template_id]["prompt"]
    entry = _math_templates().get(template_id)
    return entry["text"] if entry else template_id
