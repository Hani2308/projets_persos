"""Arabic text normalisation for Moroccan tweets (MSA and Darija in Arabic script).

Each step is a separate function so its effect can be measured on its own
(scripts/ablation.py), instead of trusting a normalisation recipe blindly.
"""
import re

DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰ]")
TATWEEL = "ـ"
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
REPEAT = re.compile(r"(.)\1{2,}")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
# letters Moroccan keyboards and Darija spelling swap freely
VARIANTS = str.maketrans({"ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "گ": "ك", "ڭ": "ك", "ڤ": "ف", "پ": "ب"})
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def strip_noise(s):
    s = URL.sub(" ", s)
    s = MENTION.sub(" ", s)
    return s.replace("#", " ").replace("_", " ")


def strip_diacritics(s):
    return DIACRITICS.sub("", s).replace(TATWEEL, "")


def unify_letters(s):
    return s.translate(ALEF).translate(VARIANTS).translate(ARABIC_DIGITS)


def squeeze_repeats(s):
    # "زويييين" -> "زويين": keeps a trace of the elongation, which carries sentiment
    return REPEAT.sub(r"\1\1", s)


def space_emojis(s):
    return EMOJI.sub(lambda m: f" {m.group(0)} ", s)


STEPS = {
    "noise": strip_noise,
    "diacritics": strip_diacritics,
    "letters": unify_letters,
    "repeats": squeeze_repeats,
    "emojis": space_emojis,
}


def normalize(s, steps=tuple(STEPS)):
    s = str(s)
    for name in steps:
        s = STEPS[name](s)
    return " ".join(s.split())
