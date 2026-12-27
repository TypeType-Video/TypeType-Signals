"""The language of a title, when a few of its words or its writing give it away.

Meaning reads every language, so a Short in Portuguese is as close to someone's taste as one they
can follow. YouTube keeps to the languages someone watches: 97 titles in a hundred over three
months of one account (2026-12-27). A title that says nothing sure has no language.
"""

import re
import unicodedata
from collections import Counter
from functools import lru_cache

# Everyday words of one language that the others here do not write.
_EVERYDAY = {
    "en": """to of in is a it on at be the and this that with you your what when how they are was
        were from his her my who why she just will can have has their its an for not when don't
        it's i'm""",
    "fr": """les des une est dans avec pour vous nous cette ces sur pas qui mais je il elle ça au
        aux du j'ai c'est mon ton son leur quand comment pourquoi être fait tu et""",
    "es": """el los las una del con para por pero cómo como este esta esto más muy cuando porque
        qué hay está tiene hacer hace mejor sin eso le lo al y""",
    "pt": """não uma você isso foi com para mais muito quando porque é são está meu minha ele ela
        como fazer melhor sem dos das na no ao seu sua essa esse um""",
    "it": """il gli della che non con per sono questo questa più come perché quando è una nel alla
        di mio cosa ho dei delle lo""",
    "de": """der die das und ist nicht mit ein eine ich du wie wenn auf für von dem den im sich so
        auch was wir zum zur aus bei""",
    "nl": """het een van niet met voor deze dit zijn wat als maar ik je naar ook bij wordt""",
    "pl": """nie jest się to na jak co czy dla tego tak ale już przez""",
    "tr": """bir bu ve için çok ne var gibi daha nasıl değil mi ile kadar""",
    "id": """yang dan ini itu untuk dengan tidak ada dari bisa kalau saat orang jadi cara di""",
    "vi": """của và là không có này cho một người được với khi những""",
    "ro": """și este nu cu pentru care din mai sunt cum când""",
}
_BY_WORD: dict[str, list[str]] = {}
for _language, _words in _EVERYDAY.items():
    for _word in dict.fromkeys(_words.split()):
        _BY_WORD.setdefault(_word, []).append(_language)
_TAGS = re.compile(r"[#@]\S+")
_WORDS = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
# Letters and marks only one of these languages writes: with one of its words, they say enough.
_LETTERS = {
    "es": "ñ¿¡",
    "pt": "ãõ",
    "de": "ß",
    "pl": "ąęłńśźż",
    "tr": "ığş",
    "vi": "ơưđạ",
    "ro": "ăț",
}
_BY_LETTER = {letter: name for name, letters in _LETTERS.items() for letter in letters}
# Two everyday words that no other language here shares, or as good as.
SURE = 1.6
AHEAD = 1.5
LETTERS_SAY = 0.8
# Other writings, by the name Unicode gives their letters. Chinese characters are read in Japanese
# too: kana tell them apart.
_WRITINGS = {
    "HIRAGANA": "ja",
    "KATAKANA": "ja",
    "CJK": "zh",
    "HANGUL": "ko",
    "CYRILLIC": "ru",
    "ARABIC": "ar",
    "DEVANAGARI": "hi",
}


@lru_cache(maxsize=50_000)
def language_of(title: str) -> str:
    """Two letters, or nothing when the title does not say."""
    found: dict[str, float] = {}
    if writing := _writing(title):
        return writing
    text = _TAGS.sub(" ", title).lower().replace("’", "'")
    for language in {_BY_LETTER[letter] for letter in set(text) & _BY_LETTER.keys()}:
        found[language] = LETTERS_SAY
    for word in set(_WORDS.findall(text)):
        languages = _BY_WORD.get(word, ())
        for language in languages:
            found[language] = found.get(language, 0) + 1 / len(languages)
    if not found:
        return ""
    first, *others = sorted(found, key=lambda name: (-found[name], name))
    second = found[others[0]] if others else 0
    return first if found[first] >= SURE and found[first] >= AHEAD * second else ""


def _writing(title: str) -> str:
    """The writing most letters are in, when it is not the Latin one."""
    if title.isascii():
        return ""
    names = Counter(
        unicodedata.name(letter, "").split(" ", 1)[0].split("-")[0]
        for letter in title
        if letter.isalpha()
    )
    kana = names["HIRAGANA"] + names["KATAKANA"]
    others = names.total() - names["LATIN"]
    if not others or others * 2 <= names.total():
        return ""
    if kana:
        return "ja"
    name = max((name for name in names if name != "LATIN"), key=names.__getitem__)
    return _WRITINGS.get(name, name.lower())
