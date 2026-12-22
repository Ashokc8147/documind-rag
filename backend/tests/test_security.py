import pytest
from fastapi import HTTPException

from app.config import Settings
from app.main import create_app
from app.security import UserRateLimiter, create_guest_token, verify_guest_token


def test_rate_limit_is_per_user_and_returns_retry_after() -> None:
    limiter = UserRateLimiter(max_requests=1, window_seconds=60)

    limiter.check("alice")
    limiter.check("bob")
    with pytest.raises(HTTPException) as error:
        limiter.check("alice")

    assert error.value.status_code == 429
    assert error.value.headers["Retry-After"].isdigit()


def test_production_rejects_missing_or_short_api_tokens() -> None:
    with pytest.raises(ValueError, match="at least 32 characters"):
        create_app(Settings(app_env="production", api_keys="short:demo"))


def test_guest_token_round_trip_and_tamper_rejection() -> None:
    signing_key = "x" * 32
    token, owner_id = create_guest_token(signing_key, lifetime_seconds=60)

    assert verify_guest_token(token, signing_key) == owner_id
    prefix, payload, signature = token.split(".")
    tampered = f"{prefix}.{payload}.{('A' if signature[0] != 'A' else 'B')}{signature[1:]}"
    assert verify_guest_token(tampered, signing_key) is None
