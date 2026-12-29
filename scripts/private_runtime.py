"""Read credentials without terminal echo, keep them only in this process, then run CLI.

Example: python scripts/private_runtime.py vision-check --config configs/vision-probe.yaml
Use --check-provider for an unbilled model-list connectivity check.
"""

from __future__ import annotations

import getpass
import json
import os
import sys


def main():
    from bookrecon.config import ReconstructionConfig

    config_path = "configs/vision-probe.yaml"
    for index, argument in enumerate(sys.argv[1:], 1):
        if argument in {"--config", "-c"} and index + 1 < len(sys.argv):
            config_path = sys.argv[index + 1]
        elif argument.startswith("--config="):
            config_path = argument.partition("=")[2]
    config = ReconstructionConfig.load(config_path)
    os.environ.setdefault("BOOKRECON_VLM_BASE_URL", config.vlm.base_url)
    os.environ.setdefault("BOOKRECON_VLM_MODEL", config.vlm.model)
    online = "--check-provider" in sys.argv or any(
        command in sys.argv for command in ["run", "vision-check", "heldout"]
    )
    name = config.vlm.api_key_env
    if online and not os.environ.get(name):
        secret = getpass.getpass(f"{name} (not saved; Enter to skip): ")
        if secret:
            os.environ[name] = secret
    if "--check-provider" in sys.argv:
        if config.missing_credentials():
            raise SystemExit("Missing model credentials or endpoint")
        import httpx

        try:
            reply = httpx.get(
                config.vlm.base_url.rstrip("/").removesuffix("/chat/completions") + "/models",
                headers={"Authorization": "Bearer " + os.environ[name]},
                timeout=30,
            )
            result = {
                "http_status": reply.status_code,
                "endpoint": config.vlm.base_url,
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
