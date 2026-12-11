"""Approximate, process-local prediction allowances and overload protection."""

from collections import OrderedDict, deque
from datetime import datetime, timezone
from threading import Lock
from time import monotonic
from zoneinfo import ZoneInfo

from fastapi import HTTPException


# ============================================================
# 1. Access policy
# ============================================================

LIMITS = {
    "guest": 3,
    "registered": 10,
    "client": None,
}

TIMEZONE = ZoneInfo("Europe/Madrid")


def current_day():
    return datetime.now(TIMEZONE).date()


# ============================================================
# 2. Trusted role lookup
# ============================================================

def firestore_role_lookup(db, identity):

    ref = db.collection("users").document(identity.uid)

    profile = ref.get()

    if not profile.exists:

        from google.api_core.exceptions import AlreadyExists

        try:

            ref.create({
                "role": "registered",
                "email": identity.email,
                "created_at": datetime.now(timezone.utc),
            })

        except AlreadyExists:

            profile = ref.get()

            return (
                profile.to_dict() or {}
            ).get("role")

        return "registered"

    return (
        profile.to_dict() or {}
    ).get("role")


# ============================================================
# 3. Lightweight prediction access
# ============================================================

class PredictionAccess:

    def __init__(
        self,
        lookup_role,
        *,
        requests_per_minute=60,
        max_actors=4096,
        role_ttl=30,
        clock=monotonic,
        day=current_day,
    ):

        if min(
            requests_per_minute,
            max_actors,
            role_ttl,
        ) <= 0:

            raise ValueError(
                "Access settings must be positive"
            )

        self._lookup_role = lookup_role

        self._rpm = requests_per_minute
        self._max_actors = max_actors
        self._role_ttl = role_ttl

        self._clock = clock
        self._day = day

        self._lock = Lock()

        self._counts = {}
        self._roles = OrderedDict()
        self._recent = deque()

        self._date = day()


    # --------------------------------------------------------
    # 3.1. Resolve role with bounded cache
    # --------------------------------------------------------

    def _role(self, identity):

        if identity.guest:

            return "guest"

        uid = identity.uid

        with self._lock:

            cached = self._roles.get(uid)

            if cached and cached[1] > self._clock():

                self._roles.move_to_end(uid)

                return cached[0]

        # Firestore lookup outside the counter lock.

        role = self._lookup_role(identity)

        with self._lock:

            self._roles[uid] = (
                role,
                self._clock() + self._role_ttl,
            )

            self._roles.move_to_end(uid)

            while len(self._roles) > self._max_actors:

                self._roles.popitem(last=False)

        return role


    # --------------------------------------------------------
    # 3.2. Reserve an accepted prediction attempt
    # --------------------------------------------------------

    def reserve(self, identity):

        role = self._role(identity)

        if role not in LIMITS or (
            not identity.guest and role == "guest"
        ):

            raise HTTPException(
                403,
                "Access denied.",
            )

        limit = LIMITS[role]

        key = (
            identity.guest,
            identity.uid,
        )

        with self._lock:

            now = self._clock()

            day = self._day()

            # Reset daily demo allowances.
            if day != self._date:

                self._counts.clear()

                self._date = day

            # Remove requests outside the rate-limit window.
            while (
                self._recent
                and self._recent[0] <= now - 60
            ):

                self._recent.popleft()

            used = self._counts.get(key, 0)

            # Guest and registered-user allowance.
            if limit is not None and used >= limit:

                raise HTTPException(
                    429,
                    "Daily demo allowance reached.",
                )

            # Technical overload protection for all users.
            if len(self._recent) >= self._rpm:

                raise HTTPException(
                    429,
                    "Service busy. Try again shortly.",
                    headers={"Retry-After": "60"},
                )

            # Only limited users need individual counters.
            if limit is not None:

                if (
                    key not in self._counts
                    and len(self._counts) >= self._max_actors
                ):

                    raise HTTPException(
                        503,
                        "Demo capacity reached.",
                    )

                used += 1

                self._counts[key] = used

            self._recent.append(now)

            return {
                "role": role,
                "limit": limit,
                "used": (
                    used if limit is not None else None
                ),
                "remaining": (
                    limit - used
                    if limit is not None
                    else None
                ),
            }