"""Read credentials without terminal echo, keep them only in this process, then run CLI.

Example: python scripts/private_runtime.py probe --config configs/vision-probe.yaml
Use --check-provider for an unbilled model-list connectivity check.
"""

from __future__ import annotations

import getpass
import json
import os
import sys


def main():
    os.environ.setdefault("BOOKRECON_VLM_BASE_URL", "https://api.deepseek.com")
    os.environ.setdefault("BOOKRECON_VLM_MODEL", "deepseek-flash")
    from bookrecon.config import ReconstructionConfig

    config_path = None
    for index, argument in enumerate(sys.argv[1:], 1):
        if argument in {"--config", "-c"} and index + 1 < len(sys.argv):
            config_path = sys.argv[index + 1]
        elif argument.startswith("--config="):
            config_path = argument.partition("=")[2]
    config = ReconstructionConfig.load(config_path)
    online = "--check-provider" in sys.argv or any(
        command in sys.argv for command in ["probe", "run", "vision-check", "ablate"]
    )
    credential_names = [config.vlm.api_key_env] if online else []
    if (
        any(command in sys.argv for command in ["probe", "run", "ablate"])
        and config.ocr.provider == "paddle" and "--spec" not in sys.argv
    ):
        credential_names.append(config.ocr.token_env)
    for name in dict.fromkeys(credential_names):
        if not os.environ.get(name):
            secret = getpass.getpass(f"{name} (not saved; Enter to skip): ")
            if secret:
                os.environ[name] = secret
    if "--check-provider" in sys.argv:
        import httpx

        try:
            reply = httpx.get(
                os.environ["BOOKRECON_VLM_BASE_URL"].rstrip("/") + "/models",
                headers={"Authorization": "Bearer " + os.environ["BOOKRECON_VLM_API_KEY"]},
                timeout=30,
            )
            result = {
                "http_status": reply.status_code,
                "endpoint": os.environ["BOOKRECON_VLM_BASE_URL"],
                "authentication_verified": reply.status_code == 200,
                "paid_inference": False,
            }
            if reply.status_code == 200:
                result["models"] = [item["id"] for item in reply.json().get("data", [])]
            from bookrecon.util import write_json

            write_json("results/records/provider-connectivity.json", result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except httpx.HTTPError:
            print(
                json.dumps(
                    {
                        "connection_verified": False,
                        "reason": "Network request failed; no credential or request headers logged",
                    }
                )
            )
            raise SystemExit(2)
        return
    from bookrecon.cli import app

    app()


if __name__ == "__main__":
    main()
