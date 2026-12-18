import re
from collections import defaultdict

SHORT_ALLOW = {"c", "r", "go", "ai", "ml", "dl", "ui", "ux", "ci", "cd", "qa"}
STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "with", "from", "into", "that", "this",
    "are", "was", "were", "yet", "set", "keep", "way", "role", "yet", "yet",
    "model", "models", "track", "program", "application", "applications", "web",
    "summary", "technical skills", "skills", "education", "experience", "projects",
    "certifications", "objective", "profile",
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)\d{3,5}[\s-]?\d{3,5}")
GPA_RE = re.compile(r"\b\d(?:\.\d{1,2})?\s*/\s*(?:10|4(?:\.0)?)\b")
DATE_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}"
    r"(?:\s*[-–]\s*(?:Present|Current|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}))?"
    r"|\b(?:19|20)\d{2}\s*[-–]\s*(?:Present|Current|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)


def clean_fields(raw_lines: list[str], neural_fields: dict[str, list[str]]) -> dict[str, list[str]]:
    full_text = "\n".join(raw_lines)
    out = defaultdict(list)

    # 1. Deterministic regex for structured patterns
    for email in EMAIL_RE.findall(full_text):
        if email not in out["EMAIL"]:
            out["EMAIL"].append(email)
    for phone in PHONE_RE.findall(full_text):
        digits = re.sub(r"\D", "", phone)
        if 10 <= len(digits) <= 13 and phone.strip() not in out["PHONE"]:
            out["PHONE"].append(phone.strip())
    for gpa in GPA_RE.findall(full_text):
        if gpa not in out["GPA"]:
            out["GPA"].append(gpa)
    for dt in DATE_RE.findall(full_text):
        if dt.strip() not in out["DATE"]:
            out["DATE"].append(dt.strip())

    # 2. First-line heuristic for ALL-CAPS / Title-Case name
    if raw_lines:
        first = raw_lines[0].strip()
        words = first.split()
        if 2 <= len(words) <= 4 and all(w.isalpha() for w in words) and first.lower() not in STOPWORDS:
            out["NAME"].append(first)

    # 3. Filter neural predictions for semantic fields
    for label in ("NAME", "DEGREE", "ORG", "TITLE", "SKILL"):
        for val in neural_fields.get(label, []):
            v = val.strip(" .,;:()[]{}")
            low = v.lower()
            if not v or low in STOPWORDS:
                continue
            if len(v) < 3 and low not in SHORT_ALLOW:
                continue
            if label == "DEGREE" and out["NAME"] and v == out["NAME"][0]:
                continue
            if v not in out[label]:
                out[label].append(v)

    return dict(out)