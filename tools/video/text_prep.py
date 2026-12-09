"""Text preparation, spacy heteronym validation, and lexicon normalization (VIDEO_NARRATION_SPEC.md Section 4)."""
import re
from pathlib import Path
from num2words import num2words
import spacy
import yaml

TOOLS_DIR = Path(__file__).resolve().parent
LEXICON_PATH = TOOLS_DIR / "lexicon.yaml"

TAG_PATTERN = re.compile(r"\b([A-Za-z]+)\[([A-Za-z_]+)\]")
DIM_PATTERN = re.compile(r"\b(\d+)\s*[x×]\s*(\d+)\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")


class HeteronymValidationError(ValueError):
    pass


def load_lexicon(path: Path = LEXICON_PATH) -> dict:
    return yaml.safe_load(path.read_text())


def _expand_number_match(match: re.Match) -> str:
    raw = match.group(0).replace(",", "")
    if "." in raw:
        parts = raw.split(".", 1)
        left = num2words(int(parts[0]))
        right = " ".join(num2words(int(ch)) for ch in parts[1])
        return f"{left} point {right}"
    return num2words(int(raw))


def prepare_cues(script_path: Path, lexicon_path: Path = LEXICON_PATH) -> list[dict]:
    lex = load_lexicon(lexicon_path)
    script = yaml.safe_load(script_path.read_text())
    het_map = {k.lower(): v for k, v in lex.get("heteronyms", {}).items()}
    watchlist = {w.lower() for w in lex.get("untagged_heteronym_watchlist", [])}
    terms = lex.get("terms", {})

    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")

    prepared = []
    for cue in script["cues"]:
        cid = cue["id"]
        raw_tagged = cue["tagged_text"].strip()
        ipa_checks = []

        # 1. Extract and validate explicit heteronym tags first
        def _replace_tag(m: re.Match) -> str:
            word, sense = m.group(1), m.group(2)
            key = f"{word.lower()}[{sense.lower()}]"
            if key not in het_map:
                raise HeteronymValidationError(f"Cue '{cid}': unknown tagged heteronym '{m.group(0)}' not in lexicon.yaml")
            entry = het_map[key]
            ipa_checks.append({
                "word": word,
                "tag": key,
                "spoken": entry["spoken"],
                "ipa_must_contain": entry.get("ipa_must_contain", ""),
                "ipa_forbid": entry.get("ipa_forbid", ""),
            })
            return f"__HET_{len(ipa_checks)-1}__"

        masked = TAG_PATTERN.sub(_replace_tag, raw_tagged)

        # 2. Run spacy POS check on remaining text to block any untagged heteronym
        doc = nlp(re.sub(r"__HET_\d+__", "placeholder", masked))
        for tok in doc:
            if tok.text.lower() in watchlist:
                raise HeteronymValidationError(
                    f"Cue '{cid}' contains untagged heteronym '{tok.text}' (POS={tok.pos_}) in: {raw_tagged!r}. "
                    f"Tag it explicitly (e.g. '{tok.text.lower()}[adj]') in script YAML."
                )

        # 3. Expand dimensions (e.g. 18x16 -> eighteen by sixteen)
        spoken = DIM_PATTERN.sub(
            lambda m: f"{num2words(int(m.group(1)))} by {num2words(int(m.group(2)))}",
            masked,
        )

        # 4. Apply domain term replacements (case-sensitive longest-first word boundaries)
        for term, tinfo in sorted(terms.items(), key=lambda kv: -len(kv[0])):
            rep = tinfo["spoken"] if isinstance(tinfo, dict) else str(tinfo)
            spoken = re.sub(rf"\b{re.escape(term)}\b", rep, spoken)

        # 5. Expand any remaining raw digits into spoken words
        spoken = NUMBER_PATTERN.sub(_expand_number_match, spoken)

        # 6. Restore heteronym spoken spellings
        for idx, hinfo in enumerate(ipa_checks):
            spoken = spoken.replace(f"__HET_{idx}__", hinfo["spoken"])

        spoken = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in spoken.splitlines() if ln.strip())
        prepared.append({
            **cue,
            "spoken_text": spoken,
            "ipa_checks": ipa_checks,
        })

    return prepared
