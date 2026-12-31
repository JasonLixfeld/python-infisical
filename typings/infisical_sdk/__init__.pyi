from typing import Literal

class _LoginResponse: ...

class _UniversalAuth:
    def login(self, client_id: str, client_secret: str) -> _LoginResponse: ...

class _Auth:
    universal_auth: _UniversalAuth

class BaseSecret:
    def __getattr__(self, name: Literal["secretValue"]) -> str: ...

class _Secrets:
    def get_secret_by_name(
        self, secret_name: str, environment_slug: str, secret_path: str, project_id: str
    ) -> BaseSecret: ...

class InfisicalSDKClient:
    auth: _Auth
    secrets: _Secrets

    def __init__(self, host: str) -> None: ...
