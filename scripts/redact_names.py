"""Find argument values that name or point to a person, so the public package can leave them out.

The public graph keeps short location and agency values as written. News reports name
officers ("थाना प्रभारी <name> सिंह", "ACP <name> Yadav") and accused persons ("home of
<name> Kumar", "<name> के पास"), and the extracted spans sometimes copy those names.
`names_person(value)` is True when a value should be left out of the public package:

  - an official's title or rank (SHO, ACP, inspector, थाना प्रभारी, उपनिरीक्षक, ...),
    "led by", "Dr.", "Shri";
  - a reference to an accused or suspect (accused, suspect, आरोपी, तस्कर, ...);
  - a common Indian surname as a separate word (Singh, Kumar, सिंह, यादव, ...), unless it
    is part of a place name (Udham Singh Nagar, Nihal Singh Wala, रामसिंहपुर);
  - a holder construction: "from X", "X's", "house of X", "alias", "निवासी", "उर्फ",
    "के पास / के घर / के कब्जे", a value ending in "को", "से" or "ने";
  - a house number with a street ("12 Some Road, Apartment B");
  - a few values found by reading the v0.1 values that no rule catches (a bare name);
    they are stored as SHA-256 hashes of the value, so this file does not repeat them.

The rule is deliberately broad: it also drops harmless values such as "पुल के पास" ("near
the bridge"), because a missed name costs more than a lost place description. The
restricted package (export_rdf.py --include-text) keeps every value.
"""

from __future__ import annotations

import hashlib
import re

_HI = r"[\wऀ-ॿ]"
TITLES_EN = (r"\b(SHO|S\.H\.O|ACP|DCP|DSP|Dy\.?\s?SP|SDPO|ASP|SSP|SP|IPS|SI|ASI|PSI|HC|Inspector|"
             r"Sub-Inspector|Sub Inspector|Constable|Head Constable|officer-in-charge|in-charge|"
             r"In-charge|OC|IC|Superintendent|Commissioner|Station House Officer|police officer|DIG|"
             r"IGP|IG|DGP|Collector|Magistrate|Tehsildar|Judge|led by|headed by|"
             r"under the (?:leadership|supervision|guidance) of|Mr|Mrs|Ms|Dr|Shri|Smt)\b")
TITLES_HI = (r"(प्रभारी|थानाध्यक्ष|थानेदार|निरीक्षक|उपनिरीक्षक|सब-इंस्पेक्टर|इंस्पेक्टर|दारोगा|दरोगा|"
             r"सिपाही|आरक्षी|हवलदार|एसएचओ|एसआई|एएसआई|डीएसपी|एसडीपीओ|एसपी|सीओ|सीएसपी|टीआई|"
             r"अधीक्षक|अधीशक|डीजीपी|तहसीलदार|न्यायाधीश|डॉ\.|श्रीमती|श्री(?!गंगानगर)|नेतृत्व|निर्देशन|मार्गदर्शन|"
             r"ने बताया)")
ACCUSED = r"(\baccused\b|\bsuspect|आरोपी|आरोपियों|अभियुक्त|तस्कर)"
SURNAMES = (rf"(?<!{_HI})(सिंह|कुमार|शर्मा|यादव|मिश्रा|मिश्र|राय|प्रसाद|भाटी|वर्मा|गुप्ता|तिवारी|पांडेय|"
            rf"पाण्डेय|चौधरी|मीणा|मीना|जाट|ठाकुर|पटेल|खान|अली|देव|दास|कौर|झा|दूबे|दुबे|मलिक)(?!{_HI})"
            r"|\b(Singh|Kumar|Sharma|Yadav|Mishra|Rai|Prasad|Verma|Gupta|Tiwari|Pandey|Choudhary|"
            r"Chaudhary|Meena|Thakur|Patel|Khan|Ali|Dev|Das|Kaur|Reddy|Rao|Naidu|Nair|Menon|Hussain|"
            r"Modi)\b")
PERSON = re.compile("|".join((TITLES_EN, TITLES_HI, ACCUSED, SURNAMES)))
PLACE_NAMES = re.compile(r"(Singh|Kumar|Meena|सिंह)\s*(Nagar|Wala|वाला|नगर|पुरा)|रामसिंहपुर|सिंहपुरा")
HOLDER = re.compile(
    r"\b(from|house of|home of|residence of|shop of|accommodation of|search of|scooter of|"
    r"possession|alias|resident of|belonging to)\b|['’]s\b"
    r"|(के|की|का)\s+(पास|घर|मकान|कब्जे|दुकान|बैग|आवास|गोदाम|ठिकाने|खेत|ऑटोमोबाइल्स)"
    r"|निवासी|उर्फ|नामक|\sको$|\sसे$|\sने$")
ADDRESS = re.compile(r"^\d+\s+\w+.*\b(Road|Drive|Street|Lane|Avenue|Apartment)\b")
MANUAL_VALUE_SHA256 = frozenset({
    "176813f8d6de51ca39818dce12804126e817080285e10396fe43084fca3d7a71",
    "c744a58daff8d8ab5497a05102e3d2d5e2cd1dad4bc27006281b6be20ec9c9c6",
})


def names_person(value: str) -> bool:
    """True if the value names or points to a person (see the module docstring)."""
    v = value.strip()
    if hashlib.sha256(v.encode("utf-8")).hexdigest() in MANUAL_VALUE_SHA256:
        return True
    if ADDRESS.search(v) or HOLDER.search(v):
        return True
    return bool(PERSON.search(PLACE_NAMES.sub(" ", v)))
