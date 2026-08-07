"""Helpers for creating OpenAI-compatible API clients from YAML config."""

import os
import re


def _resolve_api_key(model_conf: dict) -> str:
    """Resolve an API key from a literal value or an environment variable reference."""
    env_name = model_conf.get("api_key_env")
    if env_name:
        value = os.environ.get(str(env_name), "")
        if not value:
            raise ValueError(f"Environment variable '{env_name}' is not set for LLM api_key_env.")
        return value

    api_key = model_conf.get("api_key")
    if api_key is None:
        raise KeyError("LLM model config requires either 'api_key' or 'api_key_env'.")

    match = re.fullmatch(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", str(api_key))
    if match:
        env_name = match.group(1)
        value = os.environ.get(env_name, "")
        if not value:
            raise ValueError(f"Environment variable '{env_name}' is not set for LLM api_key.")
        return value
    return str(api_key)


def create_client(llm_config: dict, model_key: str) -> tuple:
    """
    Create an OpenAI-compatible client from `config/llm.yaml`.

    Args:
        llm_config: Parsed YAML config containing a top-level `models` mapping.
        model_key: Model key, for example `"example/default-model"`.

    Returns:
        `(client, model_name)` where `model_name` is the API model string to send.
    """
    if model_key not in llm_config.get("models", {}):
        raise KeyError(
            f"Model '{model_key}' not found in LLM config. "
            f"Available: {list(llm_config.get('models', {}).keys())}"
        )

    from openai import OpenAI

    model_conf = llm_config["models"][model_key]
    model_name = model_conf.get("model_name", model_key)
    client_kwargs = {
        "api_key": _resolve_api_key(model_conf),
        "base_url": model_conf["base_url"],
    }
    if "timeout" in model_conf:
        client_kwargs["timeout"] = model_conf["timeout"]
    if "max_retries" in model_conf:
        client_kwargs["max_retries"] = model_conf["max_retries"]

    client = OpenAI(**client_kwargs)
    return client, model_name
