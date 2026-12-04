"""Backend identity verification."""

import os
from dataclasses import dataclass
from uuid import UUID

import firebase_admin
from firebase_admin import auth
from fastapi import HTTPException, Request


@dataclass(frozen=True)
class Identity:
    uid: str
    email: str | None = None
    guest: bool = False


def init_auth() -> None:
    firebase_admin.initialize_app(
        options={
            "projectId": os.environ["FIREBASE_PROJECT_ID"]
        }
    )


def get_identity(request: Request) -> Identity:

    token = request.headers.get("X-User-ID-Token")

    # 1. Authenticated user
    if token is not None:
        try:
            claims = auth.verify_id_token(
                token,
                check_revoked=True,
            )

        except (
            ValueError,
            auth.InvalidIdTokenError,
            auth.ExpiredIdTokenError,
            auth.RevokedIdTokenError,
            auth.UserDisabledError,
            auth.UserNotFoundError,
        ):
            raise HTTPException(401, "Please sign in again.")

        if claims.get("email_verified") is not True:
            raise HTTPException(403, "Verify your email first.")

        return Identity(
            uid=claims["uid"],
            email=claims.get("email"),
        )

    # 2. Anonymous visitor
    try:
        guest_id = UUID(
            request.headers.get("X-Guest-ID", "")
        )

        if guest_id.version != 4:
            raise ValueError("Invalid guest ID")

    except ValueError:
        raise HTTPException(401, "Invalid guest session.")

    return Identity(
        uid=str(guest_id),
        guest=True,
    )