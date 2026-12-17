"""Score generation answers: expected-substring correctness, foreign-script characters, agreement with a reference.

    python scripts/score_answers.py --prompts P.jsonl --answers A.jsonl [--reference R.jsonl] --out S.json

Foreign script = a letter from a script the prompt's language does not use (Latin is allowed everywhere: product names,
code). zh -> Han; ru -> Cyrillic; ar -> Arabic; en / es / code / math -> Latin only. Kana, Hangul, Thai and others are
foreign everywhere.
"""
import argparse
import json
import unicodedata

ALLOWED = {"zh": {"CJK"}, "ru": {"CYRILLIC"}, "ar": {"ARABIC"}}


def script(ch):
    if not ch.isalpha():
        return None
    n = unicodedata.name(ch, "")
    if n.startswith("LATIN") or ch.isascii():
        return "LATIN"
    for k in ("CJK", "CYRILLIC", "ARABIC", "HIRAGANA", "KATAKANA", "HANGUL", "THAI", "GREEK", "HEBREW", "DEVANAGARI"):
        if n.startswith(k):
            return k
    return n.split(" ")[0] or "OTHER"


def foreign(text, lang):
    ok = {"LATIN"} | ALLOWED.get(lang, set())
    bad = [c for c in text if (s := script(c)) and s not in ok]
    return "".join(bad)


def switches(text, lang, latin_prose_ok=False):
    """Language switches a script check misses.

    Two letters of different scripts side by side inside a word: an English word glued to an Arabic suffix, a Han word
    inside a Cyrillic one (CJK next to Latin is normal Chinese typography and allowed). And, in a non-Latin answer, a
    run of 3+ lowercase Latin words ("providing on-demand access"), unless the task asks for English (translation).
    """
    import re
    out = []
    for w in text.split():
        for a, b in zip(w, w[1:]):
            sa, sb = script(a), script(b)
            if sa and sb and sa != sb and {sa, sb} != {"CJK", "LATIN"}:
                out.append(w)
                break
    if lang in ALLOWED and not latin_prose_ok:
        prose = re.sub(r"```.*?```|`[^`]*`", " ", text, flags=re.S)
        for m in re.finditer(r"(?:\b[a-z][a-z'-]*\b[ ,]+){2,}\b[a-z][a-z'-]*\b", prose):
            out.append(m.group(0))
    return out


def score(prompts, answers, reference=None):
    rows = []
    for a in answers:
        p = prompts[a["id"]]
        text = a["answer"].replace("<|im_end|>", "").replace("<|endoftext|>", "")
        r = {"id": a["id"], "lang": p.get("lang", "en"), "new_tokens": a.get("new_tokens", len(a["answer_ids"])),
             "stopped_on_eos": a.get("stopped_on_eos", a["answer"].endswith(("<|im_end|>", "<|endoftext|>"))),
             "expected_found": any(e.lower() in text.lower() for e in p.get("expect_any", [])) if p.get("expect_any")
             else None,
             "foreign_chars": foreign(text, p.get("lang", "en")),
             "switches": switches(text, p.get("lang", "en"), "translate" in a["id"])}
        if reference is not None and a["id"] in reference:
            ref = reference[a["id"]]
            x, y = a["answer_ids"], ref["answer_ids"]
            same = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            rtext = ref["answer"].replace("<|im_end|>", "").replace("<|endoftext|>", "")
            r.update({"identical_to_ref": x == y, "same_prefix_tokens": same, "ref_tokens": len(y),
                      "ref_expected_found": any(e.lower() in rtext.lower() for e in p.get("expect_any", []))
                      if p.get("expect_any") else None,
                      "ref_foreign_chars": foreign(rtext, p.get("lang", "en")),
                      "ref_switches": switches(rtext, p.get("lang", "en"), "translate" in a["id"])})
        rows.append(r)
    n = len(rows)
    agg = {"n": n,
           "expected_found": sum(bool(r["expected_found"]) for r in rows),
           "with_foreign_chars": sum(bool(r["foreign_chars"]) for r in rows),
           "with_language_switch": sum(bool(r["foreign_chars"] or r["switches"]) for r in rows),
           "stopped_on_eos": sum(bool(r["stopped_on_eos"]) for r in rows)}
    if reference is not None:
        rr = [r for r in rows if "identical_to_ref" in r]
        agg.update({"with_ref": len(rr), "identical_to_ref": sum(r["identical_to_ref"] for r in rr),
                    "ref_expected_found": sum(bool(r["ref_expected_found"]) for r in rr),
                    "ref_with_foreign_chars": sum(bool(r["ref_foreign_chars"]) for r in rr),
                    "ref_with_language_switch": sum(bool(r["ref_foreign_chars"] or r["ref_switches"]) for r in rr)})
    by = {}
    for r in rows:
        b = by.setdefault(r["lang"], {"n": 0, "expected_found": 0, "with_foreign_chars": 0})
        b["n"] += 1
        b["expected_found"] += bool(r["expected_found"])
        b["with_foreign_chars"] += bool(r["foreign_chars"])
    agg["by_lang"] = by
    return {"summary": agg, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, nargs="+")
    ap.add_argument("--answers", required=True, nargs="+")
    ap.add_argument("--reference", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompts = {j["id"]: j for f in a.prompts for j in map(json.loads, open(f, encoding="utf-8")) if j}
    answers = [json.loads(l) for f in a.answers for l in open(f, encoding="utf-8") if l.strip()]
    ref = None
    if a.reference:
        ref = {j["id"]: j for f in a.reference for j in map(json.loads, open(f, encoding="utf-8"))}
    res = score(prompts, answers, ref)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res["summary"], ensure_ascii=False))
    for r in res["rows"]:
        if r["foreign_chars"] or r["switches"] or r.get("ref_foreign_chars") or r.get("ref_switches") \
                or not r["expected_found"]:
            print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
