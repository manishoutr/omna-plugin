import pytest

from omna_plugin.engine import MaskingSession


@pytest.mark.parametrize(
    "label,secret",
    [
        ("github", "ghp_000000000000000000000000000000000000"),
        ("openai", "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGh"),
        ("stripe", "sk_" + "test_AbCdEfGhIjKlMnOpQrStUvWx"),
        ("aws", "AKIA0000000000000000"),
    ],
)
def test_common_api_key_shapes_are_masked(label: str, secret: str) -> None:
    session = MaskingSession()
    prompt = f"Please keep this {label} token safe: {secret} and continue."
    result = session.mask_text(prompt)
    assert secret not in result.masked, f"{label} key was not masked"
    assert f"Please keep this {label} token safe: " in result.masked
    assert " and continue." in result.masked


def test_fine_grained_github_token_is_masked():
    """github_pat_... is GitHub's default token type since 2022, and it can push
    to a repository. The engine's GitHub detector knows ghp_/gho_/ghu_/ghs_/ghr_
    but not this shape (found 2026-12-13), so Omna masks it itself."""
    secret = "github_pat_11ABCDEFG0123456789AB_" + "a" * 59
    session = MaskingSession()
    result = session.mask_text(f"GITHUB_TOKEN={secret}")
    assert secret not in result.masked
    assert "GITHUB_TOKEN=" in result.masked
    assert "[SECRET_GITHUB_TOKEN_" in result.masked


def test_the_same_fine_grained_token_keeps_one_stand_in():
    secret = "github_pat_11ABCDEFG0123456789AB_" + "b" * 59
    session = MaskingSession()
    first = session.mask_text(f"token {secret} here").masked
    second = session.mask_text(f"again {secret} there").masked
    token = first.split("token ")[1].split(" here")[0]
    assert secret not in first and secret not in second
    assert token in second


# Vendors whose keys the engine does not recognise (found 2026-12-13). Each
# value is invented and shaped like the vendor's own documented format.
MISSED_VENDOR_KEYS = [
    ("groq", "gsk_" + "AbCdEfGhIjKlMnOpQrStUvWxYz" * 2),
    ("linear", "lin_api_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
    ("perplexity", "pplx-" + "0123456789abcdef" * 3),
    ("replicate", "r8_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
    ("notion", "ntn_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcdefgh"),
    ("pypi", "pypi-AgEIcHlwaS5vcmc" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcdefghij"),
    ("discord", "MTAxMjM0NTY3ODkw" + "MTIzNDU2Nw" + "." + "GaBcDe" + "." + "FgHiJkLmNoPqRsTuVwXyZaBcDe" + "FgHiJkLmNoPqRs"),
]


@pytest.mark.parametrize("label,secret", MISSED_VENDOR_KEYS)
def test_current_vendor_token_shapes_are_masked(label: str, secret: str) -> None:
    session = MaskingSession()
    result = session.mask_text(f"the {label} key is {secret} here")
    assert secret not in result.masked, f"{label} key was not masked"
    assert f"the {label} key is " in result.masked


def test_ordinary_text_that_starts_like_a_token_is_left_alone() -> None:
    session = MaskingSession()
    for text in (
        "the secret_santa list is ready",
        "a pypi-AgEIcHlwaS5vcmc mirror exists",
        "r8_ is a short prefix",
        "gsk_ too short",
    ):
        assert session.mask_text(text).masked == text, text


def test_a_bare_prefix_with_nothing_after_it_is_left_alone() -> None:
    """The shape rules need the value, not the prefix: a vendor prefix on its
    own, or followed by a stub too short to be a key, is ordinary text."""
    session = MaskingSession()
    for text in (
        "pypi-",
        "pypi-AgEIcHlwaS5vcmc",
        "github_pat_",
        "github_pat_11ABCDEFG",
        "gsk_",
        "hf_",
        "npm_",
        "ntn_",
        "secret_",
        "r8_",
        "SG.",
        "sk-proj-",
        "sk-ant-",
    ):
        assert session.mask_text(text).masked == text, text
