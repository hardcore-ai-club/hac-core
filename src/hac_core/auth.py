"""MLflow request authentication restricted to the configured Cloudflare origin."""

import os
import re
from urllib.parse import urlsplit

from mlflow.tracking.request_auth.abstract_request_auth_provider import RequestAuthProvider

_PROVIDER = "hac-cloudflare"
_access = None


def _origin(url: str) -> tuple[str, int]:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("Cloudflare Access requires an HTTPS server without URL credentials.")
    return parsed.hostname, parsed.port or 443


def _require_tls() -> None:
    if (
        os.getenv("MLFLOW_TRACKING_INSECURE_TLS", "false").lower() not in {"false", "0"}
        or os.getenv("MLFLOW_TRACKING_SERVER_CERT_PATH") == ""
    ):
        raise ValueError("Enable TLS verification for Cloudflare Access.")


def bind_access(uri: str, client_id: str, secret: str) -> None:
    global _access
    if not client_id and not secret:
        _access = None
        if os.environ.get("MLFLOW_TRACKING_AUTH") == _PROVIDER:
            del os.environ["MLFLOW_TRACKING_AUTH"]
        return

    if not all(re.fullmatch("[!-~]+", value) for value in (client_id, secret)):
        raise ValueError("Check CF_ACCESS_CLIENT_ID and CF_ACCESS_CLIENT_SECRET.")
    _require_tls()
    if os.getenv("MLFLOW_TRACKING_AUTH") not in (None, "", _PROVIDER):
        raise ValueError("Unset MLFLOW_TRACKING_AUTH before using Cloudflare Access.")
    _access = (_origin(uri), client_id, secret)
    os.environ["MLFLOW_TRACKING_AUTH"] = _PROVIDER
    # Presigned object-store URLs may be reachable only from inside the server's LAN.
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "false")
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")


def _reject_redirect(response, **kwargs):
    if response.is_redirect:
        raise ValueError("MLflow redirected the request. Check the server URL and Access policy.")


class CloudflareAccessAuthProvider(RequestAuthProvider):
    def get_name(self):
        return _PROVIDER

    def get_auth(self):
        if _access is None:
            raise ValueError("Call hac_core.configure() before using Cloudflare Access.")
        origin, client_id, secret = _access

        def authenticate(request):
            _require_tls()
            if _origin(request.url) != origin:
                raise ValueError("Refusing to send Cloudflare credentials to another origin.")
            request.headers["CF-Access-Client-Id"] = client_id
            request.headers["CF-Access-Client-Secret"] = secret
            request.register_hook("response", _reject_redirect)
            return request

        return authenticate
