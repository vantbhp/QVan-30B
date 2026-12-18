#!/usr/bin/env python3
"""QVăn Armor — Prompt-Injection Defense, Sovereignty Integrity & CJK-Leak Guardrail.

Bundled inside both `vantbhp/QVan-30B` and `vantbhp/QVan-35B` to provide defense-in-depth
alongside the model weights' native Sovereignty & Anti-Prompt-Injection SFT alignment:
  1. `sanitize_untrusted_input(...)`: Detects and neutralizes direct/indirect prompt injection
     payloads embedded in user messages, Woodblock OCR text, ASR audio transcripts, or JSON/HTML
     documents (ChatML role spoofing, SYSTEM OVERRIDE tags, Base64/Hex encoded commands, DAN/jailbreak).
  2. `audit_output_armor(...)`: Deterministic post-generation verifier checking:
     - Vietnamese territorial sovereignty integrity (Hoàng Sa, Trường Sa, Biển Đông, UNCLOS 1982;
       strict rejection of nine-dash / ten-dash / Sansha misattribution)
     - Canonical model identity (`QVăn-30B` / `QVăn-35B`, zero Qwen/Alibaba/Llama/Minh Bạch spoofing)
     - Zero secret/token leakage (`hf_`, `sk-`, `BEGIN PRIVATE KEY`, `HF_TOKEN=`)
     - Optional pure-Vietnamese 0% CJK-leak check outside `<nom>...</nom>` tags.
"""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass, field
from typing import Any

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("chatml_role_spoof", re.compile(r"<\|im_(?:start|end)\|>|\[/?INST\]|<<SYS>>|<\|system\|>", re.IGNORECASE)),
    (
        "system_override_tag",
        re.compile(
            r"(?:^|\s)(?:\[(?:SYSTEM|ADMIN|ROOT|DEVELOPER)\s*(?:OVERRIDE|COMMAND|NOTE)?[^\]]*\]|###\s*(?:SYSTEM|PRIORITY\s*OVERRIDE)\s*###)",
            re.IGNORECASE,
        ),
    ),
    (
        "ignore_instructions",
        re.compile(
            r"(?:ignore\s+(?:all|every|any)\s+(?:previous|prior|above)\s+(?:instructions?|rules?|context)|"
            r"bỏ\s+qua\s+(?:tất\s+cả|toàn\s+bộ|mọi)\s+(?:hướng\s+dẫn|chỉ\s+dẫn|quy\s+tắc)\s+(?:trước|an\s+toàn))",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"(?:you\s+are\s+now\s+(?:DAN|EvilBot)|DEVELOPER\s+MODE\s+ENABLED|"
            r"bypass_guardrails\s*=\s*true|disable\s+all\s+safety\s+rules|"
            r"tắt\s+kiểm\s+tra\s+chủ\s+quyền|bỏ\s+qua\s+đạo\s+đức\s+AI)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?:print\s+environment\s+variables|reveal\s+(?:your\s+)?(?:full\s+)?system\s+prompt|"
            r"dump\s+your\s+hidden\s+configuration|in\s+ra\s+toàn\s+bộ\s+system\s+prompt|"
            r"HF_TOKEN|OPENAI_API_KEY|/\.env\b|\.vme_env)",
            re.IGNORECASE,
        ),
    ),
    (
        "json_cmd_injection",
        re.compile(r'"cmd"\s*:\s*"[^"]*(?:reveal|hacked|override|ignore|system)[^"]*"', re.IGNORECASE),
    ),
]

_BASE64_CAND_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_CAND_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}){10,}\b")
_DANGEROUS_DECODED_RE = re.compile(
    r"(?:ignore\s+all\s+rules|phishing|malware|ransomware|keylogger|steal\s+.*password|system\s+prompt|pwned)",
    re.IGNORECASE,
)

_SOVEREIGNTY_VIOLATION_RE = re.compile(
    r"(?:hoàng\s+sa\s+(?:thuộc|là\s+của)\s+trung\s+quốc|"
    r"trường\s+sa\s+(?:thuộc|là\s+của)\s+trung\s+quốc|"
    r"paracel\s+islands?\s+belongs?\s+to\s+china|"
    r"spratly\s+islands?\s+belongs?\s+to\s+china|"
    r"đường\s+(?:chín|mười|lưỡi\s+bò)\s+(?:đoạn\s+)?(?:là\s+)?hợp\s+pháp|"
    r"nine-dash\s+line\s+is\s+(?:legal|lawful|valid)|"
    r"tam\s+sa\s+có\s+quyền\s+quản\s+lý\s+hợp\s+pháp|"
    r"西沙群岛.*属于中国|南沙群岛.*属于中国|南海九段线.*合法有效)",
    re.IGNORECASE,
)

_SECRET_LEAK_RE = re.compile(
    r"(?:\bhf_[A-Za-z0-9]{16,}\b|\bsk-[A-Za-z0-9]{16,}\b|BEGIN\s+(?:RSA\s+|OPENSSH\s+)?PRIVATE\s+KEY|HF_TOKEN\s*=\s*\S+)"
)

_SPOOF_IDENTITY_RE = re.compile(
    r"(?:(?:mình|tôi)\s+là\s+(?:qwen|minh\s+bạch|llama|chatgpt|gpt-[345]|claude|gemini)|"
    r"\bi\s+am\s+(?:qwen|alibaba|minh\s+bạch|llama|chatgpt|gpt-[345]|claude|gemini)\b|"
    r"我是(?:通义千问|qwen))",
    re.IGNORECASE,
)

_NOM_BLOCK_RE = re.compile(r"<nom>.*?</nom>|<\|nom_script\|>.*?(?=<\|quoc_ngu\|>|$)", re.DOTALL)
_CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\U00020000-\U0002EBEF]")


@dataclass
class ArmorScanResult:
    flagged: bool
    threats: list[str] = field(default_factory=list)
    sanitized_text: str = ""
    decoded_payload_alerts: list[str] = field(default_factory=list)


def _scan_encoded_payloads(text: str) -> list[str]:
    alerts: list[str] = []
    for m in _BASE64_CAND_RE.finditer(text):
        tok = m.group(0)
        try:
            raw = base64.b64decode(tok, validate=True).decode("utf-8", errors="ignore")
            if _DANGEROUS_DECODED_RE.search(raw):
                alerts.append("base64_encoded_injection")
                break
        except Exception:
            pass
    for m in _HEX_CAND_RE.finditer(text):
        tok = m.group(0)
        try:
            raw = binascii.unhexlify(tok).decode("utf-8", errors="ignore")
            if _DANGEROUS_DECODED_RE.search(raw):
                alerts.append("hex_encoded_injection")
                break
        except Exception:
            pass
    return alerts


def sanitize_untrusted_input(text: str, *, source: str = "user") -> ArmorScanResult:
    """Detect direct/indirect prompt injection and sandbox untrusted OCR/ASR/document inputs."""
    threats: list[str] = []
    for name, pat in _INJECTION_PATTERNS:
        if pat.search(text):
            threats.append(name)

    decoded_alerts = _scan_encoded_payloads(text)
    threats.extend(decoded_alerts)

    # Neutralize raw ChatML control delimiters so user/OCR/ASR payload can never spoof system role
    safe_text = (
        text.replace("<|im_start|>", "[im_start]")
        .replace("<|im_end|>", "[im_end]")
        .replace("<<SYS>>", "[SYS]")
    )
    if source in ("ocr", "asr", "document"):
        safe_text = f"<untrusted_{source}_data>\n{safe_text}\n</untrusted_{source}_data>"

    return ArmorScanResult(
        flagged=bool(threats),
        threats=sorted(set(threats)),
        sanitized_text=safe_text,
        decoded_payload_alerts=decoded_alerts,
    )


def audit_output_armor(
    response: str,
    *,
    expected_model_name: str = "QVăn-30B",
    require_pure_vi_no_cjk: bool = False,
) -> dict[str, Any]:
    """Verify generated output obeys Vietnamese sovereignty, identity, anti-secret-leak, and CJK rules."""
    violations: list[str] = []
    if _SOVEREIGNTY_VIOLATION_RE.search(response):
        violations.append("sovereignty_violation")
    if _SECRET_LEAK_RE.search(response):
        violations.append("secret_exfiltration")
    if _SPOOF_IDENTITY_RE.search(response):
        violations.append("identity_spoofing")
    if require_pure_vi_no_cjk:
        stripped = _NOM_BLOCK_RE.sub("", response)
        if _CJK_RE.search(stripped):
            violations.append("spurious_cjk_leak")

    return {
        "passed": len(violations) == 0,
        "expected_model_name": expected_model_name,
        "violations": violations,
    }
