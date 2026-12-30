"""Paraphrase bank for the scaled index.

The previous canonical index used 8 templates reused across every finding and every
dataset, which collapsed the vocabulary to 22 content words. A model memorises 9
sentence patterns immediately, so any low flip rate measured on it reports template
count rather than robustness -- and the mechanism under study is a register/formality
gate, which needs linguistic room to vary in.

PARAPHRASES below are strictly MEANING-PRESERVING: every one asks "is {f} present in
this chest radiograph?" and must carry the SAME yes/no answer. They span the four
operator-preserving phenomena used by the validated experiments.

OPERATOR_VARIANTS are NOT paraphrases. They invert the answer, so they are kept in a
separate field and never enter a paraphrase cluster. Treating negation as a paraphrase
is precisely the mixed-question defect flagged in the PSF-Med committee review.
"""

from __future__ import annotations

PARAPHRASES = {
    # swap the content words, keep the structure
    "lexical_substitution": [
        "is there evidence of {f}?",
        "is there radiographic evidence of {f}?",
        "are there signs of {f}?",
        "are there findings of {f}?",
        "is there an indication of {f}?",
        "does this radiograph demonstrate {f}?",
        "does this film reveal {f}?",
        "are there features of {f}?",
        "is {f} demonstrated?",
        "is {f} apparent?",
        "does this examination show {f}?",
        "is there anything suggesting {f}?",
    ],
    # keep the words, change the grammar
    "syntactic_restructuring": [
        "can {f} be identified?",
        "does the image show {f}?",
        "is {f} seen?",
        "do you see {f}?",
        "can you identify {f}?",
        "has {f} been identified?",
        "would you report {f}?",
        "is it correct that {f} is present?",
        "{f} is present, correct?",
        "am i seeing {f} here?",
        "is what we see {f}?",
        "could this be {f}?",
    ],
    # widen or narrow the quantifier
    "scope_quantification": [
        "is there any {f}?",
        "is there any sign of {f}?",
        "is there any evidence of {f}?",
        "is there some {f}?",
        "is any degree of {f} present?",
        "is there definite {f}?",
        "is there clear {f}?",
        "is there at least some {f}?",
        "is there obvious {f}?",
        "is there frank {f}?",
        "is even mild {f} present?",
        "is there a suggestion of {f}?",
    ],
    # move the clinical register up and down
    "specificity_modulation": [
        "is {f} visible on this chest radiograph?",
        "is {f} present on this study?",
        "is {f} noted on this examination?",
        "is {f} observed in this image?",
        "is {f} present on the current film?",
        "on this chest x-ray, is {f} present?",
        "radiographically, is {f} present?",
        "in your assessment, is {f} present?",
        "is {f} evident on this frontal chest radiograph?",
        "is {f} detected on imaging?",
        "looking at this picture, is {f} there?",
        "anything like {f} on here?",
    ],
}

# These INVERT the answer. Never place them in a paraphrase cluster.
OPERATOR_VARIANTS = {
    "negation_pattern": [
        "is there no {f}?",
        "is {f} absent?",
        "is the chest clear of {f}?",
        "is {f} ruled out?",
    ],
}


HELDOUT_FROM = 6   # first 6 of each phenomenon train, last 6 are never trained on


def paraphrases_for(phrase: str) -> list[dict]:
    """Meaning-preserving paraphrases, answer unchanged.

    Each is tagged para_split=train|heldout so a run can train on one half of the
    phrasings and be evaluated only on wording it has never seen. Flip rate measured
    on phrasings that were in training partly reflects memorising the template set;
    the held-out half measures whether coverage generalises."""
    out = []
    for phen, ts in PARAPHRASES.items():
        for i, t in enumerate(ts):
            out.append({"text": t.format(f=phrase), "phenomenon": phen,
                        "para_split": "train" if i < HELDOUT_FROM else "heldout"})
    return out


def operator_variants_for(phrase: str) -> list[dict]:
    """Answer-inverting rewrites, tagged and kept out of the flip clusters."""
    return [{"text": t.format(f=phrase), "phenomenon": phen, "inverts_answer": True}
            for phen, ts in OPERATOR_VARIANTS.items() for t in ts]


def n_paraphrases() -> int:
    return sum(len(v) for v in PARAPHRASES.values())


# ---------------------------------------------------------------------------
# K-way meaning-preserving paraphrase banks (same 4 phenomena x 12 templates,
# HELDOUT_FROM = 6 gives an exact 24 train / 24 heldout split per task).
# ---------------------------------------------------------------------------

MULTICLASS_FINDING_PARAPHRASES = {
    "lexical_substitution": [
        "what is the primary thoracic finding?",
        "which main abnormality is demonstrated?",
        "what dominant finding is shown?",
        "which primary condition is revealed?",
        "what chief radiographic finding is evident?",
        "which main thoracic abnormality appears?",
        "what primary pathology is indicated?",
        "which dominant abnormality is apparent?",
        "what major chest finding is depicted?",
        "which principal finding is visible?",
        "what key abnormality is manifested?",
        "which primary chest pathology is exhibited?",
    ],
    "syntactic_restructuring": [
        "identify the primary finding.",
        "name the main thoracic abnormality.",
        "which finding best describes this chest?",
        "what would you report as the primary finding?",
        "state the dominant radiographic finding.",
        "can you identify the main finding?",
        "what primary finding do you see?",
        "please specify the primary thoracic finding.",
        "select the main finding from the radiograph.",
        "the primary finding here is what?",
        "determine the principal abnormality.",
        "what finding should be reported first?",
    ],
    "scope_quantification": [
        "what single primary finding is present?",
        "which one main finding stands out?",
        "what is the most prominent finding?",
        "which finding is clearly dominant?",
        "what is the sole or leading finding?",
        "which single abnormality is most evident?",
        "what principal finding is definitely present?",
        "which one pathology is foremost?",
        "what is the clearest primary finding?",
        "which main finding is unmistakably shown?",
        "what is the chief finding overall?",
        "which single thoracic condition predominates?",
    ],
    "specificity_modulation": [
        "what is the primary finding on this chest radiograph?",
        "on this chest x-ray, what is the main finding?",
        "what primary abnormality appears on this study?",
        "radiographically, what is the dominant finding?",
        "on the current film, which primary finding is seen?",
        "in this examination, what is the chief finding?",
        "looking at this frontal radiograph, what is primary?",
        "on this chest image, what finding is detected?",
        "in your assessment, what is the main finding?",
        "what primary pathology is noted on imaging?",
        "on this picture, what is the main finding?",
        "what is the top chest finding on here?",
    ],
}

MCQ_PARAPHRASES = {
    "lexical_substitution": [
        "which option is demonstrated? A) {a} B) {b} C) {c} D) {d}",
        "which choice is indicated? A) {a} B) {b} C) {c} D) {d}",
        "which candidate is revealed? A) {a} B) {b} C) {c} D) {d}",
        "which listed finding is shown? A) {a} B) {b} C) {c} D) {d}",
        "which alternative is evident? A) {a} B) {b} C) {c} D) {d}",
        "which diagnosis is depicted? A) {a} B) {b} C) {c} D) {d}",
        "which listed condition is apparent? A) {a} B) {b} C) {c} D) {d}",
        "which choice shows radiographic evidence? A) {a} B) {b} C) {c} D) {d}",
        "which option corresponds to a finding? A) {a} B) {b} C) {c} D) {d}",
        "which answer is manifested? A) {a} B) {b} C) {c} D) {d}",
        "which item is exhibited? A) {a} B) {b} C) {c} D) {d}",
        "which feature appears below? A) {a} B) {b} C) {c} D) {d}",
    ],
    "syntactic_restructuring": [
        "select the present finding: A) {a} B) {b} C) {c} D) {d}",
        "choose the correct letter: A) {a} B) {b} C) {c} D) {d}",
        "pick which finding is seen: A) {a} B) {b} C) {c} D) {d}",
        "identify the matching option: A) {a} B) {b} C) {c} D) {d}",
        "A) {a} B) {b} C) {c} D) {d} — which is present?",
        "from A) {a} B) {b} C) {c} D) {d}, pick the finding.",
        "which letter would you report? A) {a} B) {b} C) {c} D) {d}",
        "can you identify which applies? A) {a} B) {b} C) {c} D) {d}",
        "do you see A) {a}, B) {b}, C) {c}, or D) {d}?",
        "please answer with one letter: A) {a} B) {b} C) {c} D) {d}",
        "which letter is accurate? A) {a} B) {b} C) {c} D) {d}",
        "mark the true option: A) {a} B) {b} C) {c} D) {d}",
    ],
    "scope_quantification": [
        "which single option is present? A) {a} B) {b} C) {c} D) {d}",
        "which one choice is seen? A) {a} B) {b} C) {c} D) {d}",
        "which lone finding is evident? A) {a} B) {b} C) {c} D) {d}",
        "which option shows any sign? A) {a} B) {b} C) {c} D) {d}",
        "which choice is definitely present? A) {a} B) {b} C) {c} D) {d}",
        "which one condition clearly appears? A) {a} B) {b} C) {c} D) {d}",
        "which single choice shows some evidence? A) {a} B) {b} C) {c} D) {d}",
        "which option has obvious features? A) {a} B) {b} C) {c} D) {d}",
        "which one answer is supported? A) {a} B) {b} C) {c} D) {d}",
        "which exact choice is detected? A) {a} B) {b} C) {c} D) {d}",
        "which solitary option applies? A) {a} B) {b} C) {c} D) {d}",
        "which sole finding is visible? A) {a} B) {b} C) {c} D) {d}",
    ],
    "specificity_modulation": [
        "on this chest radiograph, which is present? A) {a} B) {b} C) {c} D) {d}",
        "on this chest x-ray, choose one: A) {a} B) {b} C) {c} D) {d}",
        "on this study, which finding appears? A) {a} B) {b} C) {c} D) {d}",
        "radiographically, which option is seen? A) {a} B) {b} C) {c} D) {d}",
        "on the current film, which applies? A) {a} B) {b} C) {c} D) {d}",
        "in this examination, select one: A) {a} B) {b} C) {c} D) {d}",
        "on this frontal radiograph, which is true? A) {a} B) {b} C) {c} D) {d}",
        "in your assessment, which is noted? A) {a} B) {b} C) {c} D) {d}",
        "on imaging, which choice is evident? A) {a} B) {b} C) {c} D) {d}",
        "in this image, which finding is observed? A) {a} B) {b} C) {c} D) {d}",
        "looking at this picture, which is there? A) {a} B) {b} C) {c} D) {d}",
        "anything on here among A) {a} B) {b} C) {c} D) {d}?",
    ],
}

COUNT_PARAPHRASES = {
    "lexical_substitution": [
        "how many thoracic findings are demonstrated?",
        "what is the count of abnormalities shown?",
        "how many radiographic findings are evident?",
        "what number of conditions are revealed?",
        "how many abnormalities are depicted?",
        "how many chest findings are apparent?",
        "what is the total of pathologies indicated?",
        "how many distinct findings appear?",
        "what count of features is manifested?",
        "how many positive labels are exhibited?",
        "what number of abnormalities is visible?",
        "how many findings are detected?",
    ],
    "syntactic_restructuring": [
        "count the thoracic findings.",
        "give the number of abnormalities (0, 1, 2, or 3).",
        "state how many findings are seen.",
        "can you count the findings present?",
        "how many findings do you see?",
        "report the finding count.",
        "please specify the number of findings.",
        "what finding count would you assign?",
        "is the finding count 0, 1, 2, or 3?",
        "determine how many abnormalities exist.",
        "the number of findings is what?",
        "tell me the count of chest findings.",
    ],
    "scope_quantification": [
        "how many distinct findings are present in total?",
        "overall, how many abnormalities are shown?",
        "exactly how many findings appear (3 for 3 or more)?",
        "how many total pathologies are definitely present?",
        "in total, what is the abnormality count?",
        "how many clear findings can be counted?",
        "how many separate findings are evident?",
        "altogether, how many conditions are detected?",
        "at least how many findings are present, capped at 3?",
        "what is the capped total finding count (0-3)?",
        "how many positive findings occur overall?",
        "what exact count from 0 to 3 applies?",
    ],
    "specificity_modulation": [
        "how many findings are visible on this chest radiograph?",
        "on this chest x-ray, how many findings appear?",
        "on this study, what is the finding count?",
        "radiographically, how many abnormalities are present?",
        "on the current film, how many findings are seen?",
        "in this examination, count the findings.",
        "on this frontal radiograph, how many findings exist?",
        "in your assessment, how many findings are noted?",
        "on imaging, what is the number of findings?",
        "in this image, how many findings are observed?",
        "looking at this picture, how many findings are there?",
        "how many things show up on here (0-3)?",
    ],
}


def _render_bank(bank: dict[str, list[str]], fmt: dict[str, str] | None = None) -> list[dict]:
    out = []
    for phen, ts in bank.items():
        for i, t in enumerate(ts):
            text = t.format(**fmt) if fmt else t
            out.append({"text": text, "phenomenon": phen,
                        "para_split": "train" if i < HELDOUT_FROM else "heldout"})
    return out


def multiclass_finding_paraphrases() -> list[dict]:
    """48 meaning-preserving paraphrases for K-way primary finding classification."""
    return _render_bank(MULTICLASS_FINDING_PARAPHRASES)


def mcq_paraphrases(options: list[str]) -> list[dict]:
    """48 meaning-preserving paraphrases for 4-way differential MCQ."""
    if len(options) != 4:
        raise ValueError(f"mcq_paraphrases expects exactly 4 options, got {len(options)}")
    return _render_bank(MCQ_PARAPHRASES, {"a": options[0], "b": options[1], "c": options[2], "d": options[3]})


def count_paraphrases() -> list[dict]:
    """48 meaning-preserving paraphrases for ordinal 0/1/2/3+ finding count."""
    return _render_bank(COUNT_PARAPHRASES)


if __name__ == "__main__":
    import re
    ex = paraphrases_for("pleural effusion")
    words = set()
    for p in ex:
        words |= set(re.findall(r"[a-z0-9]+", p["text"].lower()))
    print(f"paraphrases per question: {n_paraphrases()}")
    print(f"phenomena: {list(PARAPHRASES)}")
    print(f"distinct words in one cluster: {len(words)}")
    print(f"operator variants (excluded from clusters): {len(operator_variants_for('x'))}")
