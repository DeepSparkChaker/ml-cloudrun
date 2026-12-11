"""Role-based access and transactional prediction quotas."""

from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import HTTPException
from google.cloud import firestore
import random
import time

from google.api_core.exceptions import Aborted

LIMITS = {
    "guest": 3,
    "registered": 6,
    "client": 15,
    "suspended": 0,
}

GUEST_LIMIT = 100
GLOBAL_LIMIT = 1000
TIMEZONE = ZoneInfo("Europe/Madrid")


def reserve_quota(db, identity):
    day = datetime.now(TIMEZONE).date().isoformat()

    for attempt in range(8):
        try:
            return firestore.transactional(_reserve)(
                db.transaction(max_attempts=1),
                db,
                identity,
                day,
            )
        except (Aborted, ValueError) as exc:
            if not isinstance(exc, Aborted) and not isinstance(
                exc.__cause__, Aborted
            ):
                raise

            if attempt == 7:
                raise HTTPException(
                    503, "Service busy. Please try again."
                ) from exc

            time.sleep(random.uniform(0, min(0.1 * 2**attempt, 2)))



def _reserve(tx, db, identity, day):

    usage = db.collection("usage")

    global_ref = usage.document(f"{day}_global")
    global_used = (global_ref.get(transaction=tx).to_dict() or {}).get("used", 0)

    if global_used >= GLOBAL_LIMIT:
        raise HTTPException(429, "Daily application limit reached. Come back tomorrow.")

    # 1. Determine the trusted user role
    profile_ref = None
    new_user = False

    if identity.guest:
        role = "guest"
        key = f"guest_{identity.uid}"
    else:
        profile_ref = db.collection("users").document(identity.uid)
        profile = profile_ref.get(transaction=tx)

        new_user = not profile.exists
        role = "registered" if new_user else profile.to_dict().get("role")
        key = f"user_{identity.uid}"

    if role not in ("guest", "registered", "client") or (
        role == "guest" and not identity.guest
    ):
        raise HTTPException(403, "Access denied.")

    # 2. Read prediction counters
    user_ref = usage.document(f"{day}_{key}")
    used = (user_ref.get(transaction=tx).to_dict() or {}).get("used", 0)

    limit = LIMITS[role]

    if used >= limit:
        raise HTTPException(429, "Your daily prediction limit is reached. Come back tomorrow.")

    guest_ref = None
    guest_used = 0

    if identity.guest:
        guest_ref = usage.document(f"{day}_guests")
        guest_used = (
            guest_ref.get(transaction=tx).to_dict() or {}
        ).get("used", 0)

        if guest_used >= GUEST_LIMIT:
            raise HTTPException(429, "Guest limit reached. Sign in or come back tomorrow.")

    # 3. Reserve one prediction atomically
    if new_user:
        tx.create(profile_ref, {
            "email": identity.email,
            "role": "registered",
            "created_at": firestore.SERVER_TIMESTAMP,
        })

    tx.set(user_ref, {"used": used + 1})
    tx.set(global_ref, {"used": global_used + 1})

    if guest_ref is not None:
        tx.set(guest_ref, {"used": guest_used + 1})

    return {
        "role": role,
        "limit": limit,
        "used": used + 1,
        "remaining": limit - used - 1,
    }