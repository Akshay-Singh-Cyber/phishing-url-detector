"""Lexical and host-based features computed from the raw URL string only.

Using only the URL (no page download, no WHOIS lookup) means the API can score
a URL instantly and safely, without ever visiting a possibly malicious site.
The same function is used at training time and at prediction time, so the
model always sees features computed exactly the same way.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

SUSPICIOUS_WORDS = (
    "login", "signin", "sign-in", "verify", "verification", "account", "update",
    "secure", "security", "bank", "confirm", "password", "passwd", "webscr",
    "ebayisapi", "billing", "wallet", "unlock", "suspend", "free", "bonus",
    "lucky", "prize", "support",
)

URL_SHORTENERS = (
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rb.gy", "shorturl.at", "tiny.cc", "rebrand.ly", "s.id",
)

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_at",
    "num_question_marks",
    "num_equals",
    "num_ampersands",
    "num_percent",
    "num_digits",
    "digit_ratio",
    "letter_ratio",
    "special_char_ratio",
    "num_subdomains",
    "tld_length",
    "has_ip_host",
    "uses_https",
    "has_port",
    "has_double_slash_redirect",
    "is_shortener",
    "has_punycode",
    "suspicious_word_count",
    "url_entropy",
    "hostname_entropy",
]


def shannon_entropy(text: str) -> float:
    """Shannon entropy in bits per character. Random-looking strings score high."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _split(url: str):
    """Parse a URL. Many datasets store URLs without a scheme, so add one for parsing."""
    has_scheme = "://" in url[:12]
    parts = urlsplit(url if has_scheme else "http://" + url)
    return has_scheme, parts


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def extract_features(url: str) -> dict[str, float]:
    """Return a dict of numeric features for one URL, keys in FEATURE_NAMES order."""
    url = (url or "").strip()
    has_scheme, parts = _split(url)
    host = (parts.hostname or "").lower()
    path = parts.path or ""
    query = parts.query or ""
    lower = url.lower()

    n = len(url) or 1
    digits = sum(ch.isdigit() for ch in url)
    letters = sum(ch.isalpha() for ch in url)
    specials = sum(not ch.isalnum() for ch in url)

    labels = [p for p in host.split(".") if p]
    is_ip = _is_ip(host)
    tld = labels[-1] if labels and not is_ip else ""

    try:
        has_port = parts.port is not None
    except ValueError:  # malformed port such as "host:abc"
        has_port = True

    # "//" after the scheme part is a classic open-redirect trick
    after_scheme = url.split("://", 1)[1] if has_scheme else url

    features = {
        "url_length": len(url),
        "hostname_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_at": url.count("@"),
        "num_question_marks": url.count("?"),
        "num_equals": url.count("="),
        "num_ampersands": url.count("&"),
        "num_percent": url.count("%"),
        "num_digits": digits,
        "digit_ratio": digits / n,
        "letter_ratio": letters / n,
        "special_char_ratio": specials / n,
        "num_subdomains": max(len(labels) - 2, 0) if not is_ip else 0,
        "tld_length": len(tld),
        "has_ip_host": int(is_ip),
        "uses_https": int(lower.startswith("https://")),
        "has_port": int(has_port),
        "has_double_slash_redirect": int("//" in after_scheme),
        "is_shortener": int(any(host == s or host.endswith("." + s) for s in URL_SHORTENERS)),
        "has_punycode": int("xn--" in host),
        "suspicious_word_count": sum(lower.count(w) for w in SUSPICIOUS_WORDS),
        "url_entropy": shannon_entropy(url),
        "hostname_entropy": shannon_entropy(host),
    }
    return features


def red_flags(url: str, features: dict[str, float] | None = None) -> list[str]:
    """Human-readable reasons a URL looks risky. Used to explain API predictions."""
    f = features or extract_features(url)
    flags = []
    if f["has_ip_host"]:
        flags.append("Uses a raw IP address instead of a domain name")
    if f["num_at"]:
        flags.append("Contains '@', which can hide the real destination")
    if f["is_shortener"]:
        flags.append("Uses a URL shortener that hides the real destination")
    if f["has_punycode"]:
        flags.append("Uses punycode (xn--), common in look-alike domains")
    if f["has_double_slash_redirect"]:
        flags.append("Contains '//' in the path, a possible redirect")
    if f["suspicious_word_count"]:
        flags.append("Contains words often used in phishing (login, verify, account...)")
    if f["num_subdomains"] >= 3:
        flags.append(f"Has many subdomains ({int(f['num_subdomains'])})")
    if f["num_hyphens"] >= 4:
        flags.append(f"Has many hyphens ({int(f['num_hyphens'])})")
    if f["url_length"] > 75:
        flags.append(f"Very long URL ({int(f['url_length'])} characters)")
    if f["has_port"]:
        flags.append("Specifies a non-default port")
    if not f["uses_https"]:
        flags.append("Does not use HTTPS")
    return flags


def build_matrix(urls) -> "list[list[float]]":
    """Feature rows for many URLs, columns in FEATURE_NAMES order."""
    rows = []
    for u in urls:
        f = extract_features(str(u))
        rows.append([f[name] for name in FEATURE_NAMES])
    return rows
