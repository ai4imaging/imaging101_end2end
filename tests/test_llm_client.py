import unittest
from unittest.mock import patch

from utils.llm_client import create_client


class LLMClientConfigTests(unittest.TestCase):
    def test_create_client_passes_optional_timeout_and_max_retries(self):
        llm_config = {
            "models": {
                "kimi": {
                    "api_key": "test-key",
                    "base_url": "https://example.invalid/v1",
                    "model_name": "Kimi-k3",
                    "timeout": 45,
                    "max_retries": 0,
                }
            }
        }

        with patch("openai.OpenAI") as openai_cls:
            client, model_name = create_client(llm_config, "kimi")

        self.assertIs(client, openai_cls.return_value)
        self.assertEqual(model_name, "Kimi-k3")
        openai_cls.assert_called_once_with(
            api_key="test-key",
            base_url="https://example.invalid/v1",
            timeout=45,
            max_retries=0,
        )

    def test_create_client_reads_api_key_from_env(self):
        llm_config = {
            "models": {
                "gpt55": {
                    "api_key_env": "VENDOR2_GPUGEEK_API_KEY",
                    "base_url": "https://api.gpugeek.com/v1",
                    "model_name": "GPT-5.5",
                }
            }
        }

        with patch.dict("os.environ", {"VENDOR2_GPUGEEK_API_KEY": "env-key"}):
            with patch("openai.OpenAI") as openai_cls:
                client, model_name = create_client(llm_config, "gpt55")

        self.assertIs(client, openai_cls.return_value)
        self.assertEqual(model_name, "GPT-5.5")
        openai_cls.assert_called_once_with(
            api_key="env-key",
            base_url="https://api.gpugeek.com/v1",
        )

    def test_create_client_expands_dollar_api_key_env_reference(self):
        llm_config = {
            "models": {
                "gpt55": {
                    "api_key": "${VENDOR2_GPUGEEK_API_KEY}",
                    "base_url": "https://api.gpugeek.com/v1",
                }
            }
        }

        with patch.dict("os.environ", {"VENDOR2_GPUGEEK_API_KEY": "env-key"}):
            with patch("openai.OpenAI") as openai_cls:
                create_client(llm_config, "gpt55")

        openai_cls.assert_called_once_with(
            api_key="env-key",
            base_url="https://api.gpugeek.com/v1",
        )


if __name__ == "__main__":
    unittest.main()
