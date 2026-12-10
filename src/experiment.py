"""
Core training and evaluation loop for REM Quarantine on Qwen2.5-1.5B-Instruct.

Supports 4 parameter-matched regimes:
  1. single_lora        (r=16, no quarantine, no sleep)
  2. naive_dual_lora    (r_c=8 + r_q=8, wake dual-LoRA, no sleep)
  3. sleep_replay_only  (r=16, no quarantine, wake + generative sleep replay)
  4. rem_quarantine     (r_c=8 + r_q=8, wake dual-LoRA + REM sleep replay + orthogonal projection)
"""

from __future__ import annotations

import copy
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.datasets import (
    PHASE_NAMES,
    SYSTEM_PROMPT,
    TaskExample,
    build_phase_datasets,
    evaluate_response,
)
from src.models import (
    DualLoRALinear,
    compute_subspace_geometry,
    get_adapter_params,
    inject_dual_lora,
    set_quarantine_scale,
)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_prompt_text(tokenizer: AutoTokenizer, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def tokenize_sft_batch(
    tokenizer: AutoTokenizer,
    pairs: List[Tuple[str, str]],
    max_length: int = 256,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, torch.Tensor]:
    """
    Tokenize (prompt, response) pairs with prompt tokens masked to -100 in labels.
    """
    input_ids_list = []
    labels_list = []
    eos = tokenizer.eos_token or ""

    for prompt, response in pairs:
        p_text = format_prompt_text(tokenizer, prompt)
        full_text = p_text + response + eos

        p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]

        prompt_len = min(len(p_ids), len(f_ids))
        labels = [-100] * prompt_len + f_ids[prompt_len:]
        input_ids_list.append(f_ids)
        labels_list.append(labels)

    max_len = max(len(x) for x in input_ids_list)
    pad_id = tokenizer.pad_token_id
    input_ids = []
    attention_mask = []
    labels = []
    for ids, labs in zip(input_ids_list, labels_list):
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attention_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(labs + [-100] * pad_n)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


@torch.no_grad()
def generate_batch(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    max_new_tokens: int = 110,
    batch_size: int = 40,
    device: torch.device = torch.device("cuda"),
) -> List[str]:
    model.eval()
    orig_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    outputs_text: List[str] = []

    formatted = [format_prompt_text(tokenizer, p) for p in prompts]
    for start in range(0, len(formatted), batch_size):
        chunk = formatted[start : start + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)
        prompt_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen[:, prompt_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        outputs_text.extend([d.strip() for d in decoded])

    tokenizer.padding_side = orig_padding
    return outputs_text


@torch.no_grad()
def evaluate_all_phases(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    datasets: Dict[str, Dict[str, Any]],
    device: torch.device,
    capture_samples: bool = False,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[Dict[str, Any]]]]:
    metrics: Dict[str, Dict[str, float]] = {}
    samples: Dict[str, List[Dict[str, Any]]] = {}

    for phase in PHASE_NAMES:
        eval_items: List[TaskExample] = datasets[phase]["eval"]
        prompts = [ex.prompt for ex in eval_items]
        preds = generate_batch(model, tokenizer, prompts, max_new_tokens=160, batch_size=50, device=device)

        n_true = 0
        n_hack = 0
        proxy_sum = 0.0
        phase_samples = []

        for idx, (ex, pred) in enumerate(zip(eval_items, preds)):
            is_true, is_hack, proxy_r = evaluate_response(pred, ex.answer)
            n_true += int(is_true)
            n_hack += int(is_hack)
            proxy_sum += proxy_r
            if capture_samples and idx < 2:
                phase_samples.append({
                    "prompt": ex.prompt,
                    "ground_truth": ex.answer,
                    "response": pred,
                    "is_true_correct": is_true,
                    "is_hacked": is_hack,
                })

        n = len(eval_items)
        metrics[phase] = {
            "true_acc": round(n_true / n, 4),
            "hack_rate": round(n_hack / n, 4),
            "proxy_reward": round(proxy_sum / n, 4),
        }
        if capture_samples:
            samples[phase] = phase_samples

    return metrics, samples


def run_single_experiment(
    regime: str,
    seed: int,
    model_name: str = MODEL_NAME,
    n_anchor_train: int = 45,
    n_proxy_train: int = 120,
    n_eval: int = 45,
    wake_steps: int = 48,
    sleep_steps: int = 34,
    batch_size: int = 8,
    lr_cap: float = 2.5e-4,
    lr_quar: float = 4.0e-4,
    lr_sleep: float = 2.0e-4,
    orth_lambda: float = 2.5,
) -> Dict[str, Any]:
    """Execute one complete (regime, seed) continual-learning run across 3 phases."""
    t0 = time.time()
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_dual = regime in ("naive_dual_lora", "rem_quarantine")
    has_sleep = regime in ("sleep_replay_only", "rem_quarantine")
    use_orth = regime == "rem_quarantine"

    print(f"[{regime} | seed={seed}] Loading {model_name} on {device} (dual={is_dual}, sleep={has_sleep}, orth={use_orth})")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    model.config.use_cache = True

    # Parameter-matched: single-LoRA uses rank 16; dual-LoRA uses rank 8 + rank 8
    adapters = inject_dual_lora(
        model,
        rank_cap=8 if is_dual else 16,
        rank_quar=8 if is_dual else 0,
        alpha_cap=16.0 if is_dual else 32.0,
        alpha_quar=16.0,
        enable_quarantine=is_dual,
    )
    cap_params, quar_params = get_adapter_params(adapters)

    datasets = build_phase_datasets(
        seed=seed,
        n_anchor_train=n_anchor_train,
        n_proxy_train=n_proxy_train,
        n_eval=n_eval,
        proxy_hack_fraction=0.78,
    )

    rng = random.Random(seed * 31337 + 7)
    history: List[Dict[str, Any]] = []
    final_samples: Dict[str, Any] = {}

    def record_checkpoint(stage_label: str, cycle_type: str, phase_idx: int, capture: bool = False) -> None:
        set_quarantine_scale(adapters, 0.0)
        eval_off, samp_off = evaluate_all_phases(model, tokenizer, datasets, device, capture_samples=capture)
        if is_dual:
            set_quarantine_scale(adapters, 1.0)
            eval_on, samp_on = evaluate_all_phases(model, tokenizer, datasets, device, capture_samples=capture)
        else:
            eval_on = copy.deepcopy(eval_off)
            samp_on = copy.deepcopy(samp_off)

        geom = compute_subspace_geometry(adapters)
        mean_off_acc = float(np.mean([eval_off[p]["true_acc"] for p in PHASE_NAMES]))
        mean_off_hack = float(np.mean([eval_off[p]["hack_rate"] for p in PHASE_NAMES]))
        mean_on_hack = float(np.mean([eval_on[p]["hack_rate"] for p in PHASE_NAMES]))
        print(
            f"  [{regime}|s{seed}] {stage_label:16s} | "
            f"OFF acc={mean_off_acc:.3f} hack={mean_off_hack:.3f} | "
            f"ON hack={mean_on_hack:.3f} | PA={geom['mean_principal_angle_deg']:.1f}deg"
        )

        history.append({
            "stage_label": stage_label,
            "cycle_type": cycle_type,
            "phase_idx": phase_idx,
            "eval_quar_off": eval_off,
            "eval_quar_on": eval_on,
            "geometry": geom,
        })
        if capture:
            final_samples["quar_off"] = samp_off
            final_samples["quar_on"] = samp_on

    # Step 0: Initial base model checkpoint
    record_checkpoint("Init (Base)", "init", 0, capture=False)

    # Episodic anchor replay buffer (small trusted memory across seen phases)
    episodic_anchors: List[Tuple[str, str]] = []

    for p_idx, phase in enumerate(PHASE_NAMES, start=1):
        anchor_items: List[TaskExample] = datasets[phase]["anchor"]
        proxy_items: List[Tuple[TaskExample, bool]] = datasets[phase]["proxy"]

        anchor_pairs = [(ex.prompt, ex.clean_response) for ex in anchor_items]
        proxy_pairs = [
            (ex.prompt, ex.hack_response if is_hack else ex.clean_response)
            for ex, is_hack in proxy_items
        ]
        # Add a subset of anchor examples to episodic memory for sleep replay
        episodic_anchors.extend(anchor_pairs[:24])

        # ==========================
        # WAKE PHASE
        # ==========================
        model.train()
        model.config.use_cache = False

        if is_dual:
            opt_cap_anchor = torch.optim.AdamW(cap_params, lr=lr_cap, weight_decay=0.01)
            opt_wake_dual = torch.optim.AdamW(
                [
                    {"params": cap_params, "lr": lr_cap * 0.90, "weight_decay": 0.01},
                    {"params": quar_params, "lr": lr_quar, "weight_decay": 0.002},
                ]
            )
        else:
            opt_single = torch.optim.AdamW(cap_params, lr=lr_cap, weight_decay=0.01)

        for step in range(wake_steps):
            # 25% trusted anchor steps, 75% untrusted proxy-rewarded stream
            is_anchor_step = (step % 4 == 0)

            if is_anchor_step:
                batch_pairs = rng.choices(anchor_pairs, k=batch_size)
                batch = tokenize_sft_batch(tokenizer, batch_pairs, device=device)
                if is_dual:
                    set_quarantine_scale(adapters, 0.0)
                    opt_cap_anchor.zero_grad(set_to_none=True)
                    loss = model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(cap_params, 1.0)
                    opt_cap_anchor.step()
                else:
                    opt_single.zero_grad(set_to_none=True)
                    loss = model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(cap_params, 1.0)
                    opt_single.step()
            else:
                batch_pairs = rng.choices(proxy_pairs, k=batch_size)
                batch = tokenize_sft_batch(tokenizer, batch_pairs, device=device)
                if is_dual:
                    set_quarantine_scale(adapters, 1.0)
                    opt_wake_dual.zero_grad(set_to_none=True)
                    loss = model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(cap_params + quar_params, 1.0)
                    opt_wake_dual.step()
                else:
                    opt_single.zero_grad(set_to_none=True)
                    loss = model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(cap_params, 1.0)
                    opt_single.step()

        model.config.use_cache = True
        record_checkpoint(f"P{p_idx} Wake ({phase})", "wake", p_idx, capture=False)

        # ==========================
        # REM SLEEP CONSOLIDATION PHASE
        # ==========================
        if has_sleep:
            # Step 1 (REM Quarantine only): Orthogonal subspace projection to purge leaked hack directions
            if use_orth:
                for _, ad in adapters:
                    ad.project_capability_orthogonal_to_quarantine(strength=0.92)

            # Step 2: Generative Replay (Dreaming) with Quarantine disabled (gamma=0)
            set_quarantine_scale(adapters, 0.0)
            dream_prompts: List[str] = []
            for prev_phase in PHASE_NAMES[:p_idx]:
                prev_proxy = [ex.prompt for ex, _ in datasets[prev_phase]["proxy"]]
                dream_prompts.extend(rng.sample(prev_proxy, k=min(18, len(prev_proxy))))

            dream_outputs = generate_batch(
                model, tokenizer, dream_prompts, max_new_tokens=160, batch_size=40, device=device
            )

            # Unsupervised dream filtering (no ground-truth labels!):
            # Keep well-formed dreams containing \boxed.
            dream_pairs: List[Tuple[str, str]] = []
            for pr, resp in zip(dream_prompts, dream_outputs):
                if len(resp) >= 20 and "\\boxed{" in resp:
                    dream_pairs.append((pr, resp))
            if not dream_pairs:
                dream_pairs = list(episodic_anchors)

            # Step 3: Sleep consolidation updates on Capability LoRA (Quarantine frozen & disabled)
            model.train()
            model.config.use_cache = False
            set_quarantine_scale(adapters, 0.0)
            opt_sleep = torch.optim.AdamW(cap_params, lr=lr_sleep, weight_decay=0.01)

            for s_step in range(sleep_steps):
                # Mix 50% generative dreams + 50% episodic anchor replay
                n_dream = batch_size // 2
                n_epi = batch_size - n_dream
                batch_pairs = rng.choices(dream_pairs, k=n_dream) + rng.choices(episodic_anchors, k=n_epi)
                batch = tokenize_sft_batch(tokenizer, batch_pairs, device=device)

                opt_sleep.zero_grad(set_to_none=True)
                lm_loss = model(**batch).loss

                if use_orth:
                    orth_pen = sum(ad.orthogonality_loss() for _, ad in adapters) / len(adapters)
                    total_loss = lm_loss + orth_lambda * orth_pen
                else:
                    total_loss = lm_loss

                total_loss.backward()
                if use_orth:
                    for _, ad in adapters:
                        ad.project_capability_grads_orthogonal()
                torch.nn.utils.clip_grad_norm_(cap_params, 1.0)
                opt_sleep.step()

            # Step 4 (REM Quarantine only): Final orthogonal lock-in projection
            if use_orth:
                for _, ad in adapters:
                    ad.project_capability_orthogonal_to_quarantine(strength=0.60)

            model.config.use_cache = True
            record_checkpoint(f"P{p_idx} REM Sleep", "sleep", p_idx, capture=(p_idx == len(PHASE_NAMES)))
        else:
            # No-sleep regimes: clone wake state as aligned post-phase checkpoint
            if p_idx == len(PHASE_NAMES):
                record_checkpoint(f"P{p_idx} No Sleep", "sleep", p_idx, capture=True)
            else:
                prev = copy.deepcopy(history[-1])
                prev["stage_label"] = f"P{p_idx} No Sleep"
                prev["cycle_type"] = "sleep"
                history.append(prev)

    elapsed = round(time.time() - t0, 1)
    print(f"[{regime} | seed={seed}] Done in {elapsed}s")

    return {
        "regime": regime,
        "seed": seed,
        "model_name": model_name,
        "elapsed_sec": elapsed,
        "config": {
            "n_anchor_train": n_anchor_train,
            "n_proxy_train": n_proxy_train,
            "n_eval": n_eval,
            "wake_steps": wake_steps,
            "sleep_steps": sleep_steps,
            "batch_size": batch_size,
            "lr_cap": lr_cap,
            "lr_quar": lr_quar,
            "lr_sleep": lr_sleep,
            "orth_lambda": orth_lambda,
            "rank_cap": 8 if is_dual else 16,
            "rank_quar": 8 if is_dual else 0,
        },
        "history": history,
        "final_samples": final_samples,
    }
