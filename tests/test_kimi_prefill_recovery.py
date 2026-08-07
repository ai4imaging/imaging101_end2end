from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agents.base import BaseAgent, get_full_response
from agents.coder import CoderAgent
from agents.judge import JudgeAgent
from agents.planner import CriticAgent, PlannerAgent


class RecordingCompletions:
    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.contents[len(self.calls) - 1]
        if isinstance(item, dict):
            content = item.get("content", "")
            finish_reason = item.get("finish_reason", "stop")
            reasoning_content = item.get("reasoning_content")
        else:
            content = item
            finish_reason = "stop"
            reasoning_content = None
        message = SimpleNamespace(content=content)
        if reasoning_content is not None:
            message.reasoning_content = reasoning_content
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=message,
                    finish_reason=finish_reason,
                )
            ]
        )


class RecordingClient:
    def __init__(self, contents):
        self.completions = RecordingCompletions(contents)
        self.chat = SimpleNamespace(completions=self.completions)


class RaisingCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        raise RuntimeError("Request timed out.")


class RaisingClient:
    def __init__(self):
        self.completions = RaisingCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


class RecoveringAgent(BaseAgent):
    def _build_system_prompt(self) -> str:
        return "Return RESULT."

    def _build_user_prompt(self, context):
        return context["prompt"]

    def _response_is_valid(self, response_text: str) -> bool:
        return super()._response_is_valid(response_text) and "RESULT:" in response_text

    def _build_response_recovery_prefill(self, response_text: str, user_prompt: str):
        stripped = response_text.rstrip()
        return (stripped + "\n" if stripped else "") + "RESULT:"


class KimiPrefillRecoveryTests(unittest.TestCase):
    def test_kimi_prefill_uses_partial_assistant_message_and_omits_temperature(self):
        client = RecordingClient([" RUN"])
        messages = [{"role": "user", "content": "do one action"}]

        output = get_full_response(
            client,
            "kimi-k3",
            messages,
            max_loops=1,
            max_tokens=64,
            temperature=0.7,
            prefill="Thought: inspect\nAction:",
            top_p=0.8,
            presence_penalty=0.2,
        )

        self.assertEqual(output, "Thought: inspect\nAction: RUN")
        call = client.completions.calls[0]
        self.assertNotIn("temperature", call)
        self.assertNotIn("top_p", call)
        self.assertNotIn("presence_penalty", call)
        self.assertEqual(call["reasoning_effort"], "low")
        self.assertEqual(call["max_tokens"], 512)
        self.assertEqual(
            call["messages"][-1],
            {
                "role": "assistant",
                "content": "Thought: inspect\nAction:",
                "partial": True,
            },
        )

    def test_kimi_prefill_respects_explicit_reasoning_effort(self):
        client = RecordingClient(["PASS"])
        messages = [{"role": "user", "content": "say pass"}]

        output = get_full_response(
            client,
            "kimi-k3",
            messages,
            max_loops=1,
            max_tokens=64,
            reasoning_effort="max",
        )

        self.assertEqual(output, "PASS")
        self.assertEqual(client.completions.calls[0]["reasoning_effort"], "max")

    def test_kimi_continuation_preserves_reasoning_content(self):
        client = RecordingClient([
            {
                "content": "Part 1",
                "finish_reason": "length",
                "reasoning_content": "hidden trace",
            },
            " part 2",
        ])
        messages = [{"role": "user", "content": "continue"}]

        output = get_full_response(
            client,
            "kimi-k3",
            messages,
            max_loops=2,
            max_tokens=1024,
        )

        self.assertEqual(output, "Part 1 part 2")
        self.assertEqual(
            client.completions.calls[1]["messages"][-2],
            {"role": "assistant", "content": "Part 1", "reasoning_content": "hidden trace"},
        )

    def test_kimi_api_errors_use_bounded_retry_attempts(self):
        client = RaisingClient()
        messages = [{"role": "user", "content": "produce visible text"}]

        with patch("agents.base.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "Initial generation failed"):
                get_full_response(
                    client,
                    "kimi-k3",
                    messages,
                    max_loops=1,
                    max_tokens=64,
                )

        self.assertEqual(len(client.completions.calls), 2)

    def test_non_kimi_calls_keep_temperature_and_do_not_add_partial_message(self):
        client = RecordingClient(["hello"])
        messages = [{"role": "user", "content": "say hello"}]

        output = get_full_response(
            client,
            "gpt-4o",
            messages,
            max_loops=1,
            max_tokens=64,
            temperature=0.3,
        )

        self.assertEqual(output, "hello")
        call = client.completions.calls[0]
        self.assertEqual(call["temperature"], 0.3)
        self.assertTrue(all("partial" not in message for message in call["messages"]))

    def test_agent_retries_invalid_thought_only_response_with_prefill(self):
        client = RecordingClient(["Thought: I need to compute first.", " 42"])
        agent = RecoveringAgent(client, "kimi-k3")

        output = agent.call_llm(
            "ignored",
            max_loops=1,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, "Thought: I need to compute first.\nRESULT: 42")
        self.assertEqual(len(client.completions.calls), 2)
        recovery_call = client.completions.calls[1]
        self.assertEqual(
            recovery_call["messages"][-1],
            {
                "role": "assistant",
                "content": "Thought: I need to compute first.\nRESULT:",
                "partial": True,
            },
        )

    def test_reasoning_only_length_response_returns_for_prefill_recovery_without_continuation(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": "Thought: hidden planning without visible output",
            },
            "this continuation should not be requested",
        ])
        messages = [{"role": "user", "content": "produce visible text"}]

        output = get_full_response(
            client,
            "kimi-k3",
            messages,
            max_loops=5,
            max_tokens=64,
        )

        self.assertEqual(output, "")
        self.assertEqual(len(client.completions.calls), 1)

    def test_agent_retries_empty_reasoning_only_response_with_prefill(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": "Thought: hidden planning without visible output",
            },
            " 42",
        ])
        agent = RecoveringAgent(client, "kimi-k3")

        output = agent.call_llm(
            "ignored",
            max_loops=5,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, "RESULT: 42")
        self.assertEqual(len(client.completions.calls), 2)
        self.assertEqual(
            client.completions.calls[1]["messages"][-1],
            {
                "role": "assistant",
                "content": "RESULT:",
                "partial": True,
            },
        )

    def test_agent_retries_empty_reasoning_only_stop_response_with_prefill(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "stop",
                "reasoning_content": "Thought: hidden planning without visible output",
            },
            " 42",
        ])
        agent = RecoveringAgent(client, "kimi-k3")

        output = agent.call_llm(
            "ignored",
            max_loops=5,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, "RESULT: 42")
        self.assertEqual(len(client.completions.calls), 2)

    def test_prefill_only_recovery_candidate_does_not_count_as_success(self):
        client = RecordingClient(["", "", " 42"])
        agent = RecoveringAgent(client, "kimi-k3")

        output = agent.call_llm(
            "ignored",
            max_loops=1,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, "RESULT: 42")
        self.assertEqual(len(client.completions.calls), 3)

    def test_visible_content_wins_when_reasoning_content_is_also_present(self):
        client = RecordingClient([
            {
                "content": "RESULT: visible",
                "finish_reason": "stop",
                "reasoning_content": "Thought: hidden planning",
            }
        ])
        agent = RecoveringAgent(client, "kimi-k3")

        output = agent.call_llm(
            "ignored",
            max_loops=5,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, "RESULT: visible")
        self.assertEqual(len(client.completions.calls), 1)

    def test_planner_recovers_empty_reasoning_only_response_with_complete_plan_prefill(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": "Thought: hidden planning without visible output",
            },
            (
                " Define y = A(x) + n where x is the unknown scalar and A reads the public input.\n\n"
                "**[Proposed Strategy]** Use a direct deterministic estimator with no private files.\n\n"
                "**[Step-by-Step Plan]** Step 1: load public inputs. Step 2: compute the estimate. "
                "Step 3: save the required output arrays exactly as specified."
            ),
        ])
        agent = PlannerAgent(client, "kimi-k3")

        output = agent.call_llm(
            "Estimate one scalar from public inputs.",
            max_loops=5,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertIn("**[Problem Formulation]** Define y = A(x) + n", output)
        self.assertIn("**[Proposed Strategy]**", output)
        self.assertIn("**[Step-by-Step Plan]**", output)
        self.assertEqual(len(client.completions.calls), 2)
        self.assertEqual(
            client.completions.calls[1]["messages"][-1],
            {
                "role": "assistant",
                "content": "**[Problem Formulation]**",
                "partial": True,
            },
        )

    def test_planner_rejects_prefill_only_recovery(self):
        client = RecordingClient(["", ""])
        agent = PlannerAgent(client, "kimi-k3", prefill_retries=1)

        with self.assertRaisesRegex(RuntimeError, "valid plan"):
            agent.call_llm(
                "Estimate one scalar from public inputs.",
                max_loops=1,
                max_tokens=64,
                temperature=0.7,
            )

        self.assertEqual(len(client.completions.calls), 1)

    def test_planner_rejects_heading_only_plan(self):
        client = RecordingClient(["**[Problem Formulation]**"])
        agent = PlannerAgent(client, "kimi-k3")

        with self.assertRaisesRegex(RuntimeError, "valid plan"):
            agent.call_llm(
                "Estimate one scalar from public inputs.",
                max_loops=1,
                max_tokens=64,
                temperature=0.7,
            )

    def test_coder_recovers_empty_reasoning_only_response_with_python_prefill(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": "Thought: hidden coding without visible output",
            },
            "def solve():\n    return 1\n```",
        ])
        agent = CoderAgent(client, "kimi-k3")

        output = agent.call_llm(
            "Implement the function `solve`.",
            max_loops=5,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, "```python\ndef solve():\n    return 1\n```")
        self.assertEqual(len(client.completions.calls), 2)
        self.assertEqual(
            client.completions.calls[1]["messages"][-1],
            {
                "role": "assistant",
                "content": "```python\n",
                "partial": True,
            },
        )

    def test_critic_recovers_empty_reasoning_only_response_with_json_prefill(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": "Thought: hidden review without visible JSON",
            },
            '"decision": "PASS", "reason": "ok", "suggestion": ""}',
        ])
        agent = CriticAgent(client, "kimi-k3")

        output = agent.call_llm(
            "Return a JSON decision.",
            max_loops=5,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, '{"decision": "PASS", "reason": "ok", "suggestion": ""}')
        self.assertEqual(len(client.completions.calls), 2)
        self.assertEqual(
            client.completions.calls[1]["messages"][-1],
            {
                "role": "assistant",
                "content": "{",
                "partial": True,
            },
        )

    def test_planner_uses_initial_prefill_for_kimi(self):
        client = RecordingClient([
            (
                " Define y = A(x) + n where x is the unknown scalar and A reads public inputs.\n\n"
                "**[Proposed Strategy]** Use a deterministic estimator with public inputs only.\n\n"
                "**[Step-by-Step Plan]** Step 1: load public data. Step 2: estimate scalar. "
                "Step 3: save outputs exactly as required."
            )
        ])
        agent = PlannerAgent(client, "kimi-k3")

        output = agent.call_llm(
            "Estimate one scalar from public inputs.",
            max_loops=1,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertIn("**[Problem Formulation]** Define y = A(x) + n", output)
        self.assertEqual(
            client.completions.calls[0]["messages"][-1],
            {
                "role": "assistant",
                "content": "**[Problem Formulation]**",
                "partial": True,
            },
        )

    def test_planner_does_not_use_reasoning_content_as_visible_plan(self):
        reasoning_plan = (
            "Internal analysis before final answer.\n"
            "**[Problem Formulation]** Define y = A(x) + n where x is the unknown scalar and A reads public inputs.\n\n"
            "**[Proposed Strategy]** Use a deterministic estimator with public inputs only.\n\n"
            "**[Step-by-Step Plan]** Step 1: load public data. Step 2: estimate scalar. "
            "Step 3: save outputs exactly as required."
        )
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": reasoning_plan,
            },
            (
                " Define y = A(x) + n where x is the visible scalar answer and A reads public inputs.\n\n"
                "**[Proposed Strategy]** Use a deterministic estimator with public inputs only.\n\n"
                "**[Step-by-Step Plan]** Step 1: load public data. Step 2: estimate scalar. "
                "Step 3: save outputs exactly as required."
            ),
        ])
        agent = PlannerAgent(client, "kimi-k3")

        output = agent.call_llm(
            "Estimate one scalar from public inputs.",
            max_loops=1,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertTrue(output.startswith("**[Problem Formulation]**"))
        self.assertIn("visible scalar answer", output)
        self.assertNotIn("Internal analysis", output)
        self.assertIn("**[Proposed Strategy]**", output)
        self.assertIn("**[Step-by-Step Plan]**", output)
        self.assertEqual(len(client.completions.calls), 2)

    def test_coder_does_not_use_reasoning_content_as_visible_code(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": (
                    "I will write the implementation now.\n"
                    "```python\n"
                    "def solve():\n"
                    "    return 1\n"
                    "```\n"
                ),
            },
            "def solve():\n    return 2\n```",
        ])
        agent = CoderAgent(client, "kimi-k3")

        output = agent.call_llm(
            "Implement the function `solve`.",
            max_loops=1,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, "```python\ndef solve():\n    return 2\n```")
        self.assertEqual(len(client.completions.calls), 2)

    def test_coder_imports_do_not_retry_on_generic_max_normalization_plan(self):
        current_code = (
            "import os\n\n"
            "class InverseSolver:\n"
            "    def __init__(self):\n"
            "        pass\n"
        )
        client = RecordingClient([
            "import json\nfrom pathlib import Path",
            "import json\nfrom pathlib import Path",
            "import json\nfrom pathlib import Path",
        ])
        agent = CoderAgent(client, "kimi-k3")

        result = agent.implement_and_merge({
            "target_type": "imports",
            "current_full_code": current_code,
            "skeleton_code": current_code,
            "plan": "Apply max-normalization to the reconstructed spectrum.",
        })

        self.assertIn("import json", result)
        self.assertEqual(len(client.completions.calls), 1)

    def test_coder_strips_repeated_kimi_python_fences(self):
        agent = CoderAgent(RecordingClient([]), "kimi-k3")

        code = agent._strip_markdown(
            "```python\n"
            "``````python\n"
            "    def __init__(self):\n"
            "        self.ready = True\n"
            "``````"
        )

        self.assertEqual(code, "def __init__(self):\n        self.ready = True")

    def test_critic_does_not_use_reasoning_content_as_visible_json(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": (
                    "The plan is acceptable.\n"
                    '{"decision": "PASS", "reason": "ok", "suggestion": ""}'
                ),
            },
            '"decision": "REJECT", "reason": "visible", "suggestion": "fix"}',
        ])
        agent = CriticAgent(client, "kimi-k3")

        output = agent.call_llm(
            "Return a JSON decision.",
            max_loops=1,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, '{"decision": "REJECT", "reason": "visible", "suggestion": "fix"}')
        self.assertEqual(len(client.completions.calls), 2)

    def test_judge_does_not_use_reasoning_content_as_visible_json(self):
        client = RecordingClient([
            {
                "content": "",
                "finish_reason": "length",
                "reasoning_content": (
                    "Audit complete.\n"
                    '{"verdict": "PASS", "ticket_assigned_to": "Coder", "feedback": ""}'
                ),
            },
            '"verdict": "FAIL", "ticket_assigned_to": "Planner", "feedback": "visible"}',
        ])
        agent = JudgeAgent(client, "kimi-k3")

        output = agent.call_llm(
            "Return a JSON verdict.",
            max_loops=1,
            max_tokens=64,
            temperature=0.7,
        )

        self.assertEqual(output, '{"verdict": "FAIL", "ticket_assigned_to": "Planner", "feedback": "visible"}')
        self.assertEqual(len(client.completions.calls), 2)

    def test_agent_constructor_defaults_control_call_token_budget(self):
        client = RecordingClient(["RESULT: ok"])
        agent = RecoveringAgent(client, "kimi-k3", max_tokens=2048, max_loops=2)

        output = agent.call_llm("ignored")

        self.assertEqual(output, "RESULT: ok")
        self.assertEqual(client.completions.calls[0]["max_tokens"], 2048)


if __name__ == "__main__":
    unittest.main()
