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
