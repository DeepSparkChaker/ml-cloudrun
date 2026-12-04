"""Client for Firebase Authentication REST API."""

import os

import requests


BASE_URL = "https://identitytoolkit.googleapis.com/v1"


class AuthenticationError(Exception):
    pass


def _post(action: str, payload: dict) -> dict:
    response = requests.post(
        f"{BASE_URL}/accounts:{action}",
        params={"key": os.environ["FIREBASE_API_KEY"]},
        json=payload,
        timeout=10,
    )

    if not response.ok:
        raise AuthenticationError(
            "Authentication request failed."
        )

    return response.json()


def register(email: str, password: str) -> dict:
    return _post("signUp", {
        "email": email,
        "password": password,
        "returnSecureToken": True,
    })


def login(email: str, password: str) -> dict:
    return _post("signInWithPassword", {
        "email": email,
        "password": password,
        "returnSecureToken": True,
    })


def send_verification(token: str) -> None:
    _post("sendOobCode", {
        "requestType": "VERIFY_EMAIL",
        "idToken": token,
    })


def reset_password(email: str) -> None:
    _post("sendOobCode", {
        "requestType": "PASSWORD_RESET",
        "email": email,
    })


def get_account(token: str) -> dict:
    return _post("lookup", {
        "idToken": token,
    })["users"][0]
def refresh(refresh_token: str) -> dict:
    response = requests.post(
        "https://securetoken.googleapis.com/v1/token",
        params={"key": os.environ["FIREBASE_API_KEY"]},
        data={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
        timeout=10,
    )

    if not response.ok:
        raise AuthenticationError("Please sign in again.")

    result = response.json()

    return {
        "idToken": result["id_token"],
        "refreshToken": result["refresh_token"],
        "expiresIn": result["expires_in"],
        "localId": result["user_id"],
    }