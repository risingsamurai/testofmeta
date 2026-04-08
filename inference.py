"""
inference.py — Hackathon submission entry point.

Runs the RCA baseline agent on all three difficulties (easy/medium/hard)
using the OpenAI-compatible client pointed at HuggingFace inference router.

Environment variables required:
  API_BASE_URL  — e.g. https://router.huggingface.co/v1
  MODEL_NAME    — e.g. meta-llama/Llama-3.3-70B-Instruct
  HF_TOKEN      — your HuggingFace API token

Runtime: < 20 minutes on 2 vCPU / 8 GB RAM
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve()
load_dotenv(_ROOT.parent / ".env")
load_dotenv()

# Mandatory environment variables with defaults / fallbacks
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

from openai import OpenAI

from models import Action, ActionType, RCAReport
from server.environment import RCAEnvironment
from server.grader import grade

# OpenAI-compatible client configured from env vars above (robust to missing creds)
try:
    client = OpenAI(
        base_url=API_BASE_URL,
        api_key=HF_TOKEN,
    )
except Exception:
    client = None


def print_start(task, env_name, model):
    print(f"[START] task={task} env={env_name} model={model}", flush=True)


def print_step(step, action, reward, done, error):
    # error is a boolean flag: False -> null, True -> error
    done_str = "true" if done else "false"
    error_str = "null" if not error else "error"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_str} error={error_str}", flush=True)


def print_end(success, steps, score, rewards_list):
    success_str = "true" if success else "false"
    rewards_str = ",".join(f"{r:.2f}" for r in rewards_list)
    print(f"[END] success={success_str} steps={steps} score={score:.2f} rewards={rewards_str}", flush=True)


def _action_to_str(action: Action) -> str:
    # Strict evaluator format: return only the action_type string
    return action.action_type.value


def call_llm(prompt: str, system: str | None = None) -> str:
    """OpenAI-compatible LLM call."""
    # Safety: if client is not initialized, return empty string
    if client is None:
        return ""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=1000,
            temperature=0,
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        return ""


def parse_action(text: str) -> Action:
    """Parse LLM output into a typed Action, with fallback."""
    try:
        clean = text.strip()
        if clean.startswith("```"):
            lines = clean.split("\n")
            clean = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        data = json.loads(clean)
        if isinstance(data.get("rca_report"), dict):
            data["rca_report"] = RCAReport(**data["rca_report"])
        return Action.model_validate(data)
    except Exception:
        return Action(
            action_type=ActionType.FORM_HYPOTHESIS,
            hypothesis=f"Parse failed. Raw: {text[:200]}",
        )


def build_prompt(state, history: list) -> str:
    services = list(state.service_metrics.keys())
    metrics_summary = []
    for svc, m in state.service_metrics.items():
        metrics_summary.append(
            f"  {svc}: status={m.status}, error_rate={m.error_rate:.2%}, "
            f"latency_p99={m.latency_p99_ms}ms"
        )

    return f"""You are an expert SRE investigating a production incident.

ALERT: {state.alert}

SERVICES AND CURRENT STATUS:
{chr(10).join(metrics_summary)}

QUERIES REMAINING: {state.queries_remaining}/{state.max_queries}

INVESTIGATION HISTORY (last 8 steps):
{chr(10).join(history[-8:]) if history else "No investigation yet."}

INSTRUCTIONS:
- Investigate systematically: check metrics, logs, traces, dependencies
- Form hypotheses to record your reasoning (free, no budget cost)
- When confident, submit your RCA
- Be efficient: you have limited queries

RESPOND WITH VALID JSON ONLY. Choose one action:

Query a service:
{{"action_type": "query_metrics", "target_service": "<name>"}}
{{"action_type": "query_logs", "target_service": "<name>"}}
{{"action_type": "pull_traces", "target_service": "<name>"}}
{{"action_type": "query_dependencies", "target_service": "<name>"}}

Record reasoning (free):
{{"action_type": "form_hypothesis", "hypothesis": "<your reasoning>"}}

Submit final analysis:
{{"action_type": "submit_rca", "rca_report": {{
  "root_cause_service": "<service_name>",
  "root_cause_type": "<latency|error_rate|crash|memory_leak|network|dependency_failure>",
  "affected_services": ["<svc1>", "<svc2>"],
  "causal_chain": ["<event1>", "<event2>", "<event3>"],
  "summary": "<2-3 sentence summary>",
  "suggested_fix": "<concrete remediation steps>",
  "confidence": 0.85
}}}}

Available services: {services}
JSON only, no explanation:"""


def run_for_difficulty(difficulty: str) -> dict:
    env = RCAEnvironment(difficulty)
    state = env.reset()

    rewards_list: list[float] = []
    history: list[str] = []
    last_report = None
    submitted_success = False
    start_time = time.time()
    MAX_STEPS = 18

    # Emit start line
    print_start(task=difficulty, env_name="rca-agent-env", model=MODEL_NAME)

    last_step = 0
    try:
        for step_num in range(MAX_STEPS):
            step = step_num + 1
            last_step = step

            # time limit guard
            if time.time() - start_time > 300:
                break

            # Safe LLM call
            try:
                raw = call_llm(
                    build_prompt(state, history),
                    system="You are an expert SRE. Respond only with valid JSON, no markdown, no explanation.",
                )
            except Exception:
                raw = ""

            # If LLM produced nothing, still emit a STEP with llm_fail
            if not raw:
                print_step(step, "llm_fail", 0.00, False, True)
                rewards_list.append(0.00)
                history.append("llm_fail")
                continue

            # Parse action safely
            try:
                action = parse_action(raw)
            except Exception:
                print_step(step, "llm_fail", 0.00, False, True)
                rewards_list.append(0.00)
                history.append("llm_fail")
                continue

            # Execute action against environment safely
            try:
                observation = env.step(action)
                # Capture submitted report for grading when agent successfully submits RCA
                if action.action_type == ActionType.SUBMIT_RCA and observation.success:
                    try:
                        last_report = action.rca_report
                    except Exception:
                        last_report = None
            except Exception:
                print_step(step, _action_to_str(action), 0.00, False, True)
                rewards_list.append(0.00)
                history.append(_action_to_str(action))
                continue

            state = env.state()

            # Extract reward and done flags
            reward_value = 0.00
            done_flag = False
            try:
                if observation.reward is not None:
                    reward_value = float(observation.reward.step_reward)
                    done_flag = bool(observation.reward.done)
            except Exception:
                reward_value = 0.00
                done_flag = False

           error_flag = False if getattr(observation, "success", False) else True
            act_str = _action_to_str(action)
            print_step(step, act_str, reward_value, done_flag, error_flag)
            rewards_list.append(reward_value)
            history.append(act_str)

            # If environment indicates done, stop after printing the STEP
            if done_flag:
                break
    finally:
        if last_report is None:
            last_report = RCAReport(
                root_cause_service="unknown",
                root_cause_type="unknown",
                affected_services=[],
                causal_chain=["Investigation did not complete within budget"],
                summary="Agent exhausted query budget without submitting RCA.",
                suggested_fix="Increase query budget or improve agent efficiency.",
                confidence=0.0,
            )

        final_state = env.state()
        scores = grade(last_report, final_state, env.raw_scenario)
        final_score = float(scores.get("final_score", 0.0))
        success_flag = final_score > 0.5
        # Steps reported must match printed steps (length of rewards_list)
        steps_reported = len(rewards_list)
        print_end(success_flag, steps_reported, final_score, rewards_list)

        return {
            "difficulty": difficulty,
            "scenario_id": state.scenario_id,
            "scores": scores,
            "steps_taken": steps_reported,
            "time_elapsed_seconds": round(time.time() - start_time, 1),
        }


def main() -> None:
    results = []

    for difficulty in ["easy", "medium", "hard"]:
        try:
            result = run_for_difficulty(difficulty)
            results.append(result)
        except Exception:
            # keep failure record but do not emit extra stdout
            results.append({"difficulty": difficulty, "error": "failed", "scores": {"final_score": 0.0}})

    with open(_ROOT.parent / "inference_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    main()
