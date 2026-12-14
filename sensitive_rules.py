from base64 import urlsafe_b64decode
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum


class Category(StrEnum):
    TCKN = "TCKN"
    CARD = "KART"
    IBAN = "IBAN"
    EMAIL = "E-POSTA"
    PHONE = "TELEFON"
    PASSWORD = "PAROLA"
    API_KEY = "API ANAHTARI"


class Status(StrEnum):
    VERIFIED = "checksum"
    CANDIDATE = "format"
    SUSPECTED = "context"
    INVALID = "invalid"


@dataclass(frozen=True)
class Match:
    category: Category
    status: Status
    basis: str
    start: int
    end: int
    value: str = field(repr=False)
    label_span: tuple[int, int] | None = None


def field_label(names: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{names})[ \t]*(?:[:=#][ \t]*)?[\s]*\Z", re.IGNORECASE)


NUMBER_LABELS = {
    Category.TCKN: field_label(r"tckn|t\.?\s*c\.?(?:\s+kimlik)?|kimlik(?:\s+(?:no\.?|numaras[ıi]))?"),
    Category.CARD: field_label(r"(?:kredi\s+|banka\s+)?kart[ıi]?(?:\s+(?:no\.?|numaras[ıi]))?|(?:credit\s+)?card(?:\s+(?:no\.?|number))?|pan"),
    Category.PHONE: field_label(r"tel\.?|telefon(?:\s+numaras[ıi])?|phone|mobile|gsm|cep"),
}
IBAN_LABEL = field_label("iban")
OTHER_NUMBER_LABEL = field_label(
    r"sipari[şs](?:\s+no\.?)?|order(?:\s+id)?|seri(?:\s+(?:no\.?|numaras[ıi]))?|serial(?:\s+(?:no\.?|number))?"
    r"|[üuū]r[üuū]n\s+kodu|product\s+code|ref(?:erans|erence)?|stok|sku|id"
)

NUMBERS = re.compile(r"(?<![\w+])(?<![0-9][.,])[0-9]+(?:\s*[\-–]\s*[0-9]+|\s+[0-9]+)*(?!\w|[.,][0-9])")
OCR_NUMBERS = re.compile(r"(?<![\w+])[0-9OIlSB]+(?:[ \t\-–]+[0-9OIlSB]+)*(?!\w|[.,][0-9])")
OCR_DIGITS = str.maketrans("OIlSB", "01158")
MOBILE = re.compile(
    r"(?<![\w+])(?<![0-9][.,])(?:(?:\+90|0)[ \t.\-]*)?(?:\(0?5[0-9]{2}\)|5[0-9]{2})"
    r"[\s.\-]*[0-9]{3}[\s.\-]*[0-9]{2}[\s.\-]*[0-9]{2}(?!\w|[.,][0-9])"
)
FOREIGN_DIAL_CODE = re.compile(r"\+[0-9]{1,3}[ \t.\-]*\Z")
NUMBER_PRECEDES = re.compile(r"[0-9][ \t.\-]+\Z")
NUMBER_CONTINUES = re.compile(r"[ \t.\-]+[0-9]")
TR_START = re.compile(r"(?<!\w)[Tt][Rr](?=\s*[0-9])[A-Za-z0-9]*(?!\w)")
IBAN_CHUNK = re.compile(r"\s+([A-Za-z0-9]+)(?!\w)")
TR_LAYOUT = re.compile(r"TR[0-9]{7}0[A-Z0-9]{16}")

EMAIL_ATOM = r"[A-Z0-9_+%\-]+"
DOMAIN_PART = r"[A-Z0-9](?:[A-Z0-9\-]{0,61}[A-Z0-9])?"
EMAIL = re.compile(
    rf"(?<![\w.@%+\-])(?P<local>{EMAIL_ATOM}(?:\s*\.\s*{EMAIL_ATOM})*)\s*@\s*"
    rf"(?P<domain>(?:{DOMAIN_PART}\s*\.\s*)+[A-Z]{{2,63}})(?![\w@\-]|\.[\w.\-])",
    re.IGNORECASE,
)
EMAIL_FIELD_PREFIX = re.compile(r"(?<!\w)(e[ -]?(?:mail|posta)(?:[ \t]+(?:address|adresi))?)[ \t]*[:=][ \t]*\Z", re.I)

KNOWN_KEY = re.compile(r"(?<![\w\-])(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{82}"
                       r"|(?:AKIA|ASIA)[A-Z0-9]{16}|sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,200}"
                       r"|sk-[A-Za-z0-9]{48})(?![\w\-])")
JWT = re.compile(r"(?<![\w.\-])(eyJ[A-Za-z0-9_\-]{5,480})\.eyJ[A-Za-z0-9_\-]{2,8192}\.[A-Za-z0-9_\-]{12,2048}(?![\w.\-])")
PASSWORD_LABEL = re.compile(r"(?<!\w)(?:password|passphrase|passwd|pwd|parola|şifre|sifre|secret)(?!\w)", re.IGNORECASE)
PASSWORD_FIELD = re.compile(r"(?:password|passphrase|passwd|pwd|parola|şifre|sifre)[ \t]*[:=]?", re.IGNORECASE)
API_FIELD = r"(?:api[ _\-]+(?:key|token)|(?-i:AP[lL1])[ _\-]+(?:key|token)(?=[ \t]*[:=]))"
TOKEN_FIELD = rf"(?:{API_FIELD}|access[ _\-]+token|secret[ _\-]+key|client[ _\-]+secret)"
API_ASSIGNMENT_LABEL = re.compile(rf"{TOKEN_FIELD}[ \t]*[:=]", re.IGNORECASE)
KEY_LABEL = re.compile(
    rf"(?<!\w)(?:{TOKEN_FIELD}|authorization|bearer)(?!\w)",
    re.IGNORECASE,
)
ASSIGNMENT = re.compile(r"[ \t]*(?:[:=])[ \t\r\n]*")
SPACE = re.compile(r"\s+")
BEARER = re.compile(r"bearer[ \t]+", re.IGNORECASE)
VALUE = re.compile(r'''"(?P<double>[^"\n]+)"|'(?P<single>[^'\n]+)'|(?P<plain>[^\s,;]+)''')
KEY_VALUE = re.compile(r"[a-zA-Z0-9_+./=~\-]{8,}")
HIDDEN = frozenset("*•●▪◦·.… ")
PASSWORD_MARKS = re.compile(r"(?:[*•●▪◦·.…][ \t]*){4,}(?!\S)")
PLACEHOLDERS = {"none", "null", "hidden", "redacted", "password", "parola", "unknown", "required",
                "gizli", "boş", "your_api_key", "your_token", "example", "changeme"}


def digits(value: str) -> str:
    return "".join(char for char in value if "0" <= char <= "9")


def valid_tckn(value: str) -> bool:
    if len(value) != 11 or value[0] == "0" or not (value.isascii() and value.isdigit()):
        return False
    nums = [int(char) for char in value]
    tenth = (7 * sum(nums[:9:2]) - sum(nums[1:9:2])) % 10
    return nums[9] == tenth and nums[10] == sum(nums[:10]) % 10


def valid_card(value: str) -> bool:
    if (not 13 <= len(value) <= 19 or value[0] == "0" or len(set(value)) == 1
            or not (value.isascii() and value.isdigit())):
        return False
    total = 0
    for index, char in enumerate(reversed(value)):
        digit = int(char) * (2 if index % 2 else 1)
        total += digit - 9 if digit > 9 else digit
    return total % 10 == 0


def valid_iban(value: str) -> bool:
    if not TR_LAYOUT.fullmatch(value) or not 2 <= int(value[2:4]) <= 98:
        return False
    shifted = value[4:] + value[:4]
    expanded = "".join(str(ord(char) - 55) if char.isalpha() else char for char in shifted)
    return int(expanded) % 97 == 1


def iban_with_one_ocr_insertion(value: str) -> str | None:
    """Accept one extra OCR digit only when MOD-97 yields one distinct IBAN."""
    if len(value) != 27 or not value.startswith("TR"):
        return None
    candidates = {candidate for index in range(2, len(value)) if value[index].isdigit()
                  if valid_iban(candidate := value[:index] + value[index + 1:])}
    return candidates.pop() if len(candidates) == 1 else None


def label_at(pattern: re.Pattern[str], text: str, start: int) -> tuple[int, int] | None:
    label = pattern.search(text, max(0, start - 80), start)
    return label.span() if label else None


NUMBER_CHECKS = {Category.TCKN: (valid_tckn, "TCKN check digits"), Category.CARD: (valid_card, "Luhn")}


def number_matches(text: str) -> Iterator[Match]:
    for mobile in MOBILE.finditer(text):
        start, end = mobile.span()
        label = label_at(NUMBER_LABELS[Category.PHONE], text, start)
        if (label_at(OTHER_NUMBER_LABEL, text, start) or FOREIGN_DIAL_CODE.search(text, max(0, start - 12), start)
                or (not label and NUMBER_PRECEDES.search(text, max(0, start - 12), start))
                or NUMBER_CONTINUES.match(text, end)):
            continue
        dialled = digits(mobile[0])
        prefix, national = dialled[:-10], dialled[-10:]
        if prefix not in (("90",) if mobile[0].startswith("+") else ("", "0")):
            continue
        if len(set(national[3:])) > 1:
            yield Match(Category.PHONE, Status.CANDIDATE, "TR mobile format", start, end, "+90" + national, label)

    for match in NUMBERS.finditer(text):
        start, end = match.span()
        labels = [(category, span) for category, pattern in NUMBER_LABELS.items()
                  if (span := label_at(pattern, text, start)) is not None]
        if not labels and label_at(OTHER_NUMBER_LABEL, text, start):
            continue
        value = digits(match[0])
        if labels:
            category, label = labels[0]
        elif len(value) == 11:
            category, label = Category.TCKN, None
        elif 13 <= len(value) <= 19:
            category, label = Category.CARD, None
        else:
            continue
        if category == Category.PHONE:
            if len(value) >= 7:
                yield Match(category, Status.INVALID, "TR mobile format", start, end, value, label)
            continue
        check, basis = NUMBER_CHECKS[category]
        yield Match(category, Status.VERIFIED if check(value) else Status.INVALID, basis, start, end, value, label)

    for match in OCR_NUMBERS.finditer(text):
        raw = match[0]
        if not 1 <= sum(ord(char) in OCR_DIGITS for char in raw) <= 2:
            continue
        for category, (check, basis) in NUMBER_CHECKS.items():
            label = label_at(NUMBER_LABELS[category], text, match.start())
            if label and check(value := digits(raw.translate(OCR_DIGITS))):
                yield Match(category, Status.SUSPECTED, f"{basis} after OCR digit substitutions",
                            *match.span(), value, label)


def iban_matches(text: str) -> Iterator[Match]:
    for match in TR_START.finditer(text):
        start, end = match.span()
        value = match[0].upper()
        label = label_at(IBAN_LABEL, text, start)
        while len(value) < 26 and (following := IBAN_CHUNK.match(text, end)):
            chunk = following[1]
            if text[following.end():].lstrip(" \t").startswith((":", "=")):
                break
            if chunk.isalpha() and (len(value) < 10 or (len(chunk) > 4 and len(value) + len(chunk) != 26)):
                break
            value += chunk.upper()
            end = following.end()
        following = IBAN_CHUNK.match(text, end)
        if len(value) == 26 and following and following[1].isdigit() and "\n" not in following[0]:
            value += following[1]
            end = following.end()
        if len(value) >= 10 or label:
            verified = valid_iban(value)
            corrected = None if verified else iban_with_one_ocr_insertion(value)
            status = (Status.VERIFIED if verified else
                      Status.SUSPECTED if corrected is not None else Status.INVALID)
            yield Match(Category.IBAN, status, "TR structure + MOD-97", start, end,
                        corrected or value, label)


def credential_matches(text: str, block_ends: set[int]) -> Iterator[Match]:
    for match in KNOWN_KEY.finditer(text):
        yield Match(Category.API_KEY, Status.CANDIDATE, "provider prefix and shape", *match.span(), match[0])
    for match in JWT.finditer(text):
        header = match[1]
        try:
            claims = json.loads(urlsafe_b64decode(header + "=" * (-len(header) % 4)))
        except (ValueError, UnicodeError):
            continue
        if isinstance(claims, dict) and isinstance(claims.get("alg"), str) and claims["alg"].lower() not in ("", "none"):
            yield Match(Category.API_KEY, Status.CANDIDATE, "JWT header and signed structure", *match.span(), match[0])

    for category, pattern in ((Category.PASSWORD, PASSWORD_LABEL), (Category.API_KEY, KEY_LABEL)):
        for label in pattern.finditer(text):
            assignment = ASSIGNMENT.match(text, label.end())
            bearer = label[0].lower() == "bearer"
            separator = assignment or SPACE.match(text, label.end())
            if not separator:
                continue
            start = separator.end()
            if (category == Category.PASSWORD and PASSWORD_FIELD.fullmatch(label[0])
                    and "\n" not in text[label.end():start]):
                marks = PASSWORD_MARKS.match(text, start)
                if marks:
                    yield Match(category, Status.SUSPECTED, "filled masked password field", marks.start(),
                                marks.end(), marks[0].strip(), label.span())
                    continue
            if category == Category.API_KEY and label[0].lower() == "authorization":
                scheme = BEARER.match(text, start)
                if scheme:
                    start = scheme.end()
            match = VALUE.match(text, start)
            if not match:
                continue
            value = match[match.lastgroup]
            clean = value.strip()
            if (len(clean) < 3 or set(clean) <= HIDDEN or re.fullmatch(r"[xX]{3,}", clean)
                    or clean.strip("[]()<> ").casefold() in PLACEHOLDERS
                    or (clean.endswith(":") and match.lastgroup == "plain")):
                continue
            if not (assignment or bearer or label.end() in block_ends or match.lastgroup != "plain"):
                if not (any(char.isalpha() for char in clean) and any(char.isdigit() for char in clean)):
                    continue
            if category == Category.API_KEY and not KEY_VALUE.fullmatch(value):
                continue
            yield Match(category, Status.SUSPECTED, "visible value beside label", *match.span(match.lastgroup),
                        value, label.span())


def find_matches(text: str, block_ends: set[int]) -> Iterator[Match]:
    yield from iban_matches(text)
    for match in EMAIL.finditer(text):
        local = "".join(match["local"].split())
        domain = "".join(match["domain"].split()).lower()
        if len(local) <= 64 and len(domain) <= 253:
            label = EMAIL_FIELD_PREFIX.search(text, 0, match.start())
            yield Match(Category.EMAIL, Status.CANDIDATE, "email syntax", *match.span(), f"{local}@{domain}",
                        label.span(1) if label else None)
    yield from credential_matches(text, block_ends)
    yield from number_matches(text)
