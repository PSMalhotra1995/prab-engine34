
import os, re
from typing import Dict, Any
from openai import OpenAI

DEBUG = False
def _dbg(x):
    if DEBUG:
        print("[PRAB v34 DEBUG]", x)

def _sanitize_key(k: str) -> str:
    if not k: return ""
    for z in ["\u200b","\u200c","\u200d","\ufeff"]:
        k = k.replace(z,"")
    return "".join(ch for ch in k if ord(ch) < 128).strip()

def _client(api_key: str) -> OpenAI:
    return OpenAI(api_key=_sanitize_key(api_key))

SYSTEM_PROMPT = """
You are PR.A.B — a registrar-grade neurosurgical triage assistant for CUH.
Use this structure:

- Age + Sex first line (e.g., 68M).
- Presenting complaint + duration
- PMH
- MH (neurosurgically relevant only)
- SH (functional baseline)
- O/e
- Imaging summary (≤2 lines: key finding + key negatives)

(Insert one blank line here.)

Then EITHER:
- **Missing Information Required** (ONLY if engine triggers), OR
- **Triage Status – <icon>** and **Plan** (when the information is sufficient).

Keep concise and neutral (no protocol names or definitive operative instructions).
"""

def _t(x: str) -> str:
    return (x or "").lower()

def _normalize_newlines(s: str) -> str:
    return s.replace("\\\\n", "\n").replace("\\r\\n", "\n").replace("\\n", "\n")

def _parse_age_sex(t: str):
    lines = (t or "").strip().splitlines()
    first = (lines[0] if lines else "").strip().lower()

    m = re.match(r'^\s*(\d{1,3})\s*([mf])\b', first)
    if m:
        return m.group(1), m.group(2).upper()

    m = re.search(r'(?im)^\s*age[:\s]+(\d{1,3})\b', (t or ""))
    if m:
        age = m.group(1)
        head = "\n".join(lines[:5]).lower()
        sex = 'M' if re.search(r'\bmale\b', head) else ('F' if re.search(r'\bfemale\b', head) else None)
        return age, sex

    head = "\n".join(lines[:5]).lower()
    sex = 'M' if re.search(r'\bmale\b', head) else ('F' if re.search(r'\bfemale\b', head) else None)
    return None, sex

def _first_line_age_sex(ref_text: str) -> str:
    age, sex = _parse_age_sex(ref_text)
    if age and sex: return f"{age}{sex}"
    if age: return f"Age {age}"
    return "Age Not provided"

def _force_age_sex(text: str, ref: str) -> str:
    lines = [ln for ln in text.split("\n")]
    while lines and lines[0].strip() == "":
        lines.pop(0)
    first = _first_line_age_sex(ref)
    if not lines:
        return first
    if not re.match(r'^\d{1,3}[MF]$', lines[0]):
        lines[0] = first
    return "\n".join(lines)

def _imaging_blankline(text: str) -> str:
    lines = text.split("\n")
    out = []
    for i, ln in enumerate(lines):
        out.append(ln)
        if re.match(r'(?i)^imaging summary', ln.strip()):
            if i+1 < len(lines) and lines[i+1].strip() != "":
                out.append("")
    res = "\n".join(out)
    res = re.sub(r"\n{3,}", "\n\n", res)
    return res

def _strip_model_missing(text: str) -> str:
    return re.sub(r'(?is)\n*\s*Missing Information Required:.*$', "", text).strip()

def _negated(span_before: str) -> bool:
    return bool(re.search(r'(no|not|denies|without|afebrile|no\s+associated)\b', (span_before[-60:] or "")))

def _pos(text: str, pat: str) -> bool:
    tl = _t(text)
    for m in re.finditer(pat, tl):
        before = tl[max(0, m.start()-80):m.start()]
        if not _negated(before):
            return True
    return False

def _is_benign_sdh(text: str) -> bool:
    tl = _t(text)
    if not (("sdh" in tl) or ("subdural" in tl)):
        return False
    size_ok = any(re.search(p, tl) for p in [
        r"(?:up to|≤|<=)\s*(5|6)\s*mm",
        r"no\s+more\s+than\s*(5|6)\s*mm",
        r"measur(?:es|ing)\s*(?:no\s+more\s+than\s*)?(5|6)\s*mm"
    ])
    benign = ("no midline shift" in tl) or ("no mass effect" in tl) or ("no significant mass effect" in tl)
    gcs_ok = ("gcs 15" in tl) or ("gcs 15/15" in tl) or ("e4, v5, m6" in tl) or ("e4 v5 m6" in tl)
    return size_ok and benign and gcs_ok

def _infection_trigger(text: str) -> bool:
    pats = [
        r"fever|pyrexia|febrile",
        r"purulent|pus|discharge",
        r"abscess|empyema|collection",
        r"wound\s+infection|dehiscence|sinus\s+to\s+skin",
        r"meropenem|vancomycin|linezolid|piperacillin|tazobactam",
    ]
    return any(_pos(text, p) for p in pats)

def _ces_trigger(text: str) -> bool:
    pats = [
        r"urinary\s+retention",
        r"\bpvr\b|post-void|postvoid",
        r"saddle\s+(anaesthesia|anesthesia|numbness)",
        r"(reduced|flaccid)\s+anal\s+tone",
        r"faecal\s+incontinence|fecal\s+incontinence",
        r"bilateral\s+sciatica|progressive\s+bilateral\s+leg\s+neurology",
    ]
    return any(_pos(text, p) for p in pats)

def _operative_trigger(text: str) -> bool:
    if _is_benign_sdh(text):
        return False
    pats = [
        r"midline\s+shift",
        r"mass\s+effect",
        r"herniation|uncal|tonsillar",
        r"hydrocephalus|dilated\s+ventricles",
        r"decline\s+in\s+gcs|drop\s+in\s+gcs",
        r"compressed\s+basal\s+cisterns|effaced|sulcal\s+effacement",
    ]
    return any(_pos(text, p) for p in pats)

def _has_full_radiology_report(t: str) -> bool:
    tl = (t or "").lower()
    if "report pending" in tl or "no imaging available" in tl:
        return False
    if "imaging report" in tl:
        return True
    core_terms = [
        "midline shift", "mass effect", "ventricle", "cistern",
        "extra-axial", "intra-axial", "sulcal", "oedema", "edema",
        "fracture", "enhancement", "herniation", "hydrocephalus",
        "dwi", "adc"
    ]
    hits = sum(1 for k in core_terms if k in tl)
    return hits >= 3 and len(tl) > 250

def _missing_list(text: str):
    if _is_benign_sdh(text):
        _dbg("Benign SDH guard active; no missing prompts.")
        return []
    items = []
    if _infection_trigger(text):
        items += [
            "CRP, WCC, temperature.",
            "Recent infections and blood cultures (if relevant).",
            "Wound status (if post-op): dehiscence, discharge, sinus to skin.",
            "Immunosuppression status and antibiotics already given (drug, dose, time).",
        ]
    if _ces_trigger(text):
        items += [
            "Post-void residual bladder scan.",
            "Saddle anaesthesia, anal tone, and S2–S4 sensation.",
        ]
    if _operative_trigger(text):
        items += [
            "FBC (Hb, WCC, platelets).",
            "Coagulation (PT, APTT, INR).",
            "U&E (Na, K+, Creatinine/eGFR).",
            "Group & Save / Crossmatch.",
            "Last dose/time of any anticoagulant/antiplatelet.",
        ]
    # Deduplicate
    seen = set(); out = []
    for x in items:
        if x not in seen:
            out.append(x); seen.add(x)
    return out

def _render_concise_plan(ref_text: str) -> str:
    if _is_benign_sdh(ref_text):
        return "\n".join([
            "**Plan**",
            "- Local conservative management appropriate.",
            "- Hold DOAC; discuss reversal with local Haematology as clinically indicated.",
            "- Neurological observations; re-refer urgently if deterioration or imaging worsens.",
            "- Repeat imaging per local policy if clinical change."
        ])
    return "\n".join([
        "**Plan**",
        "- Manage locally with observation unless clinical/radiological change.",
        "- If concerns arise, discuss with CUH for assessment +/- transfer.",
        "- Re-refer with updated imaging and exam if deterioration."
    ])

def _call_llm(api_key: str, user_prompt: str) -> str:
    client = _client(api_key)
    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role":"system","content": SYSTEM_PROMPT},
            {"role":"user","content": user_prompt}
        ],
    )
    return resp.output_text

def initial_phase_llm(api_key: str, referral_text: str) -> Dict[str, Any]:
    prompt = (
        f"Referral text:\n{referral_text}\n\n"
        "Task: Produce the SUMMARY only.\n"
        "- Do NOT include any 'Missing Information', 'Plan', or 'Triage' sections.\n"
        "- Keep 'Imaging summary' ≤2 lines (key finding + key negatives). Keep concise."
    )
    raw = _call_llm(api_key, prompt)
    raw = _normalize_newlines(raw)
    raw = _force_age_sex(raw, referral_text)
    raw = _imaging_blankline(raw)

    gaps = _missing_list(referral_text)

    # Imaging gating: force full report unless benign SDH clearly applies
    has_full = _has_full_radiology_report(referral_text)
    benign = _is_benign_sdh(referral_text)
    if not has_full and not benign:
        if "Complete radiology report (not just a summary)." not in gaps:
            gaps = ["Complete radiology report (not just a summary)."] + gaps

    if gaps:
        summary_only = _strip_model_missing(raw)
        miss = "**Missing Information Required:**\n" + "\n".join(f"- {x}" for x in gaps)
        out = (summary_only.strip() + "\n\n" + miss + "\n").strip()
        return {"text": out, "missing_triggered": True}
    else:
        out = _strip_model_missing(raw).strip() + "\n\n_Core information present. Ready to generate triage and plan._\n"
        return {"text": out, "missing_triggered": False}

def final_phase_llm(api_key: str, referral_text: str, referrer_update: str) -> str:
    combined = (referral_text or "") + "\n" + (referrer_update or "")
    if _missing_list(combined):
        init = initial_phase_llm(api_key, combined)
        return init["text"]

    prompt = (
        f"Referral text (complete):\n{combined}\n\n"
        "Task: Produce SUMMARY only (no plan text). Keep imaging ≤2 lines and insert a blank line after the imaging block."
    )
    raw = _call_llm(api_key, prompt)
    raw = _normalize_newlines(raw)
    raw = _force_age_sex(raw, combined)
    raw = _imaging_blankline(raw)

    # Strip any model-added plan/triage; we render our own concise plan + triage
    summary_only = re.sub(r'(?is)\*\*?\s*plan.*$', '', raw).strip()
    summary_only = re.sub(r'(?is)triage\s*status.*$', '', summary_only).strip()

    icon = "🟢" if _is_benign_sdh(combined) else "🟠"
    concise_plan = _render_concise_plan(combined)

    out = summary_only + "\n\n" + f"Triage Status – {icon}\n\n" + concise_plan
    return out.strip()
