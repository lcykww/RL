import asyncio
import json
import os
import re
import torch
from typing import Any

from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager
from verl.utils.reward_score import default_compute_score
from verl.workers.rollout.sglang_rollout.http_server_engine import AsyncHttpServerAdapter


@register("auxparam")
class AuxParamRewardManager(AbstractRewardManager):
    """
    Reward manager that keeps reward logic unchanged (GRPO/GSPO compatible) and
    additionally produces segmentation parameters from an SGLang-served auxiliary model:
      - aux_segment_cuts: per-sample list[int] of strictly increasing cut points within [1, valid_resp_len-1]
      - aux_segment_weights: per-sample list[float] of non-negative weights summing to 1 (len = len(cuts) + 1)

    The raw lists are returned via reward_extra_info; ray_trainer.py later converts them into
    token-level tensors (aux_segment_ids / aux_token_weights) for the policy loss to consume.
    """

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", **kwargs):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key

        # External SGLang model settings (configurable via reward_model.reward_kwargs)
        self.aux_model_path: str | None = kwargs.get("aux_model_path")
        self.aux_prompt_template: str | None = None
        self.aux_prompt_file: str | None = kwargs.get("aux_prompt_file")
        self.aux_parse_json: bool = bool(kwargs.get("aux_parse_json", True))
        self.aux_json_key_cuts: str = str(kwargs.get("aux_json_key_cuts", "cuts"))
        self.aux_json_key_weights: str = str(kwargs.get("aux_json_key_weights", "weights"))

        # SGLang server/engine kwargs
        sglang_cfg: dict[str, Any] = kwargs.get("aux_sglang", {}) or {}
        # Defaults (can be overridden via YAML)
        self.sglang_args = dict(
            model_path=self.aux_model_path,
            dtype=sglang_cfg.get("dtype", "bfloat16"),
            mem_fraction_static=sglang_cfg.get("gpu_memory_utilization", 0.5),
            enable_memory_saver=True,
            base_gpu_id=0,
            gpu_id_step=1,
            tp_size=sglang_cfg.get("tp_size", 1),
            node_rank=0,
            dist_init_addr=None,
            nnodes=1,
            trust_remote_code=bool(sglang_cfg.get("trust_remote_code", True)),
            max_running_requests=sglang_cfg.get("max_num_seqs", 256),
            port=int(sglang_cfg.get("port", 32000 + (os.getpid() % 10000))),
            mm_attention_backend="fa3",
            attention_backend=sglang_cfg.get("attention_backend", "fa3"),
            skip_tokenizer_init=True,
            is_embedding=False,
            timeout=float(sglang_cfg.get("timeout", 60.0)),
            max_attempts=int(sglang_cfg.get("max_attempts", 3)),
            retry_delay=float(sglang_cfg.get("retry_delay", 2.0)),
            max_connections=int(sglang_cfg.get("max_connections", 2000)),
            max_start_wait_time=float(sglang_cfg.get("max_start_wait_time", 300.0)),
            first_rank_in_node=True,
        )

        # Generation sampling params for segmentation LLM
        self.sampling_params = dict(
            n=1,
            max_new_tokens=int(kwargs.get("aux_gen_max_new_tokens", 256)),
            temperature=float(kwargs.get("aux_temperature", 0.0)),
            top_p=float(kwargs.get("aux_top_p", 1.0)),
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=float(kwargs.get("aux_repetition_penalty", 1.0)),
            stop=kwargs.get("aux_stop", None),
        )

        # Load prompt template from file if provided
        if self.aux_prompt_file:
            try:
                with open(self.aux_prompt_file, "r", encoding="utf-8") as f:
                    self.aux_prompt_template = f.read()
            except Exception:
                self.aux_prompt_template = None

        # Sensible default prompt if none provided
        if not self.aux_prompt_template:
            self.aux_prompt_template = (
                "You are a helpful assistant. Given a user PROMPT and an ANSWER, "
                "segment the ANSWER into contiguous parts at token boundaries. "
                "Return only a compact JSON with two fields: \"cuts\" and \"weights\".\n\n"
                "- cuts: a list of strictly increasing integer indices where the segmentation cuts occur, "
                "within [1, L-1], where L is the number of tokens in ANSWER.\n"
                "- weights: a list of non-negative floats of length len(cuts)+1 that sums to 1, one weight per segment.\n\n"
                "PROMPT:\n{prompt}\n\nANSWER:\n{response}\n\n"
                "JSON: {\"cuts\": [..], \"weights\": [..]}"
            )

        # SGLang adapter (launch server in a child process)
        self._engine: AsyncHttpServerAdapter | None = None
        if self.aux_model_path:
            try:
                self._engine = AsyncHttpServerAdapter(
                    timeout=self.sglang_args["timeout"],
                    max_attempts=self.sglang_args["max_attempts"],
                    retry_delay=self.sglang_args["retry_delay"],
                    max_start_wait_time=self.sglang_args["max_start_wait_time"],
                    first_rank_in_node=self.sglang_args["first_rank_in_node"],
                    **{k: v for k, v in self.sglang_args.items() if k not in {"timeout", "max_attempts", "retry_delay", "max_start_wait_time", "first_rank_in_node"}},
                )
                print(
                    f"[AuxParamRewardManager] SGLang server launched at {self._engine.server_args.host}:{self._engine.server_args.port} "
                    f"with model={self.aux_model_path}"
                )
            except Exception as e:
                print(f"[AuxParamRewardManager] Failed to launch SGLang server: {e}")
                self._engine = None

    def _build_aux_prompt(self, prompt_str: str, resp_str: str) -> str:
        try:
            return self.aux_prompt_template.format(prompt=prompt_str, response=resp_str)
        except Exception:
            return f"PROMPT:\n{prompt_str}\n\nANSWER:\n{resp_str}\n"

    def _parse_json_cuts_weights(self, text: str) -> tuple[list[int], list[float]]:
        m = re.search(r"\{[\s\S]*?\}", text)
        if not m:
            return [], [1.0]
        block = m.group(0)
        try:
            obj = json.loads(block)
            cuts = [int(x) for x in obj.get(self.aux_json_key_cuts, [])]
            weights = [float(x) for x in obj.get(self.aux_json_key_weights, [])]
            return cuts, weights
        except Exception:
            return [], [1.0]

    def _infer_segments_and_weights(self, prompt_str: str, resp_str: str, resp_token_ids: torch.Tensor):
        if self._engine is None:
            return [], [1.0]
        prompt = self._build_aux_prompt(prompt_str, resp_str)
        loop = asyncio.new_event_loop()
        try:
            out = loop.run_until_complete(
                self._engine.async_generate(prompt=prompt, sampling_params=self.sampling_params)
            )
        finally:
            loop.close()

        # Try to robustly extract text from different possible response shapes
        text = None
        try:
            if isinstance(out, dict):
                text = out.get("text")
                if text is None and "choices" in out and out["choices"]:
                    text = out["choices"][0].get("text")
            elif isinstance(out, list) and len(out) > 0:
                first = out[0]
                text = first.get("text") or first.get("output_text") or first.get("generated_text")
        except Exception:
            text = None
        if not isinstance(text, str) or len(text) == 0:
            return [], [1.0]

        cuts, weights = ([], [1.0])
        if self.aux_parse_json:
            cuts, weights = self._parse_json_cuts_weights(text)
        return cuts, weights

    def __call__(self, data, return_dict: bool = False):
        # 1) Reward: unchanged (prefer rm_scores if present)
        if "rm_scores" in data.batch.keys():
            reward_tensor = data.batch["rm_scores"]
        else:
            reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
            for i in range(len(data)):
                item = data[i]
                prompt_ids = item.batch["prompts"]
                resp_ids = item.batch["responses"]
                attn = item.batch["attention_mask"]
                p_len = prompt_ids.shape[-1]
                valid_p = int(attn[:p_len].sum().item())
                valid_r = int(attn[p_len:].sum().item())
                prompt_str = self.tokenizer.decode(prompt_ids[-valid_p:], skip_special_tokens=True)
                resp_str = self.tokenizer.decode(resp_ids[:valid_r], skip_special_tokens=True)
                score = self.compute_score(
                    data_source=item.non_tensor_batch.get(self.reward_fn_key, "unknown"),
                    solution_str=resp_str,
                    ground_truth=item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None),
                    extra_info=item.non_tensor_batch.get("extra_info", {}),
                )
                reward = score["score"] if isinstance(score, dict) else score
                if valid_r > 0:
                    reward_tensor[i, valid_r - 1] = reward

        # 2) Segmentation params: boundaries + weights (per-sample lists)
        reward_extra: dict[str, list[Any]] = {"aux_segment_cuts": [], "aux_segment_weights": []}
        for i in range(len(data)):
            item = data[i]
            prompt_ids = item.batch["prompts"]
            resp_ids = item.batch["responses"]
            attn = item.batch["attention_mask"]
            p_len = prompt_ids.shape[-1]
            valid_p = int(attn[:p_len].sum().item())
            valid_r = int(attn[p_len:].sum().item())
            prompt_str = self.tokenizer.decode(prompt_ids[-valid_p:], skip_special_tokens=True)
            resp_str = self.tokenizer.decode(resp_ids[:valid_r], skip_special_tokens=True)

            cuts, weights = self._infer_segments_and_weights(prompt_str, resp_str, resp_ids[:valid_r])
            # sanitize under per-sample valid_r; training-time tensorization will re-check again
            cuts = sorted(int(c) for c in cuts if 1 <= int(c) < max(valid_r, 1))
            S = len(cuts) + 1
            if len(weights) != S or S == 0:
                cuts, weights = [], [1.0]
            s = float(sum(max(0.0, float(w)) for w in weights))
            weights = [float(max(0.0, float(w)) / s) for w in weights] if s > 0 else [1.0]

            reward_extra["aux_segment_cuts"].append(cuts)
            reward_extra["aux_segment_weights"].append(weights)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra}
        else:
            return reward_tensor


def aux_dummy_reward(*args, **kwargs):
    # Only for triggering module import via config.custom_reward_function
    return 0.0
