#!/usr/bin/env python3
"""Empirical prompt comparison probe for Numbat pick commands (glue_stick vs small_block).

Compares candidate natural-language pick instructions across 3 independent signals:
  1. Stack alignment against ``config/objects.yaml`` (``pick_instruction`` and ``synonyms`` used by
     ``vla_adapter``, ``coordinator``, ``session_runner``, and ``laptop/parser`` without config edits).
  2. Tokenizer efficiency under SmolVLM2's tokenizer (token count and subword fragmentation).
  3. Embedding & zero-shot action separation on pretrained ``lerobot/smolvla_base`` (pinned commit
     from ``vla/env/smoke.py``): cosine similarity between cross-class prompt embeddings plus L2 /
     max-abs action-chunk delta when feeding identical image + state + noise with different prompts.

Outputs ``prompt_probe.json`` and ``prompt_probe.md`` with a ranked recommendation.

Examples:
    uv run --project vla/env/train python vla/train/prompt_probe.py --device cuda --out outputs/prompt_probe
    python vla/train/prompt_probe.py --no-model --out outputs/prompt_probe_alignment
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_GLUE_PROMPTS: tuple[str, ...] = (
    "pick up the glue stick",
    "grab the glue stick",
)
DEFAULT_BLOCK_PROMPTS: tuple[str, ...] = (
    "pick up the small block",
    "pick up the cube",
    "pick up the block",
    "pick up the wooden cube",
)

_VERB_PREFIXES: tuple[str, ...] = (
    "pick up the ",
    "pick up a ",
    "pick up ",
    "grab the ",
    "grab a ",
    "grab ",
    "grasp the ",
    "grasp a ",
    "grasp ",
    "lift the ",
    "lift a ",
    "lift ",
    "pick the ",
    "pick a ",
    "pick ",
    "take the ",
    "take a ",
    "take ",
    "collect all ",
    "collect the ",
)


def _load_smoke_module():
    smoke_path = REPO_ROOT / "vla" / "env" / "smoke.py"
    if not smoke_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_numbat_probe_smoke", smoke_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _normalize(text: str) -> str:
    return " ".join(text.strip().rstrip(".!").casefold().split())


def load_objects_yaml(config_dir: Path | str | None = None) -> dict[str, Any]:
    """Load ``config/objects.yaml`` (DEC-010)."""
    cfg_dir = Path(config_dir) if config_dir else Path(os.environ.get("NUMBAT_CONFIG_DIR", REPO_ROOT / "config"))
    path = cfg_dir / "objects.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def extract_noun_phrase(prompt: str) -> str:
    """Extract the object noun phrase from a pick/grab command."""
    norm = _normalize(prompt)
    for prefix in _VERB_PREFIXES:
        if norm.startswith(prefix):
            return norm[len(prefix) :].strip()
    return norm


def score_stack_alignment(
    prompt: str,
    target_class: str,
    objects_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Signal 1: score how cleanly ``prompt`` aligns with ``config/objects.yaml`` & Numbat's ROS/parser stack."""
    classes = list(objects_cfg.get("classes", []))
    by_name = {str(c["name"]): c for c in classes}
    if target_class not in by_name:
        raise KeyError(f"Unknown target_class {target_class!r}; known: {sorted(by_name)}")

    cls_cfg = by_name[target_class]
    canonical_pick = str(cls_cfg["pick_instruction"])
    norm_prompt = _normalize(prompt)
    norm_pick = _normalize(canonical_pick)
    exact_pick_match = norm_prompt == norm_pick

    # Build synonym ownership table matching laptop/numbat_laptop/parser.py
    alias_owner: dict[str, str] = {}
    for c in classes:
        cname = str(c["name"])
        for term in [cname, cname.replace("_", " "), *(c.get("synonyms") or [])]:
            alias_owner[_normalize(str(term))] = cname

    noun = extract_noun_phrase(prompt)
    owner = alias_owner.get(noun)
    matches_parser_synonym = owner == target_class
    matches_other_class = owner if (owner is not None and owner != target_class) else None

    changes_needed: list[str] = []
    if matches_other_class is not None:
        changes_needed.append(f"CONFLICT: noun '{noun}' belongs to class '{matches_other_class}' in objects.yaml")
    else:
        if not exact_pick_match:
            changes_needed.append(
                f"vla_adapter / session_runner: differs from objects.yaml pick_instruction ('{canonical_pick}')"
            )
        if not matches_parser_synonym:
            changes_needed.append(
                f"laptop/parser + objects.yaml: noun '{noun}' is not in '{target_class}' synonyms "
                f"{list(cls_cfg.get('synonyms') or [])}"
            )

    if matches_other_class is not None:
        score = 0.0
    elif exact_pick_match and matches_parser_synonym:
        score = 1.0
    elif matches_parser_synonym:
        score = 0.65
    elif exact_pick_match:
        score = 0.5
    else:
        score = 0.2

    return {
        "prompt": prompt,
        "target_class": target_class,
        "canonical_pick_instruction": canonical_pick,
        "extracted_noun": noun,
        "exact_pick_instruction_match": exact_pick_match,
        "matches_parser_synonym": matches_parser_synonym,
        "matches_other_class": matches_other_class,
        "requires_config_change": bool(changes_needed),
        "changes_needed": changes_needed,
        "alignment_score": score,
    }


def analyze_tokenization(prompts: Sequence[str], tokenizer: Any) -> dict[str, dict[str, Any]]:
    """Signal 2: measure token count and per-word subword fragmentation under SmolVLM2's tokenizer."""
    report: dict[str, dict[str, Any]] = {}
    for prompt in prompts:
        encoded = tokenizer(prompt, add_special_tokens=False)
        token_ids = list(encoded["input_ids"])
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            tokens = [str(t) for t in tokenizer.convert_ids_to_tokens(token_ids)]
        else:
            tokens = [str(i) for i in token_ids]

        words = [w for w in re.findall(r"[A-Za-z0-9_]+", prompt) if w]
        fragmented_words: dict[str, int] = {}
        for w in words:
            w_ids = tokenizer(w, add_special_tokens=False)["input_ids"]
            if len(w_ids) > 1:
                fragmented_words[w] = len(w_ids)

        word_count = max(1, len(words))
        token_count = len(token_ids)
        report[prompt] = {
            "token_count": token_count,
            "word_count": len(words),
            "subword_ratio": round(token_count / word_count, 3),
            "fragmented_words": fragmented_words,
            "tokens": tokens,
            "token_ids": [int(i) for i in token_ids],
        }
    return report


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _get_text_embeddings(policy: Any):
    vlm_expert = getattr(getattr(policy, "model", policy), "vlm_with_expert", None)
    if vlm_expert is not None:
        vlm = vlm_expert.get_vlm_model() if hasattr(vlm_expert, "get_vlm_model") else getattr(vlm_expert, "vlm", None)
        if vlm is not None:
            text_model = getattr(vlm, "text_model", None)
            if text_model is not None and hasattr(text_model, "get_input_embeddings"):
                return text_model.get_input_embeddings()
            if hasattr(vlm, "get_input_embeddings"):
                return vlm.get_input_embeddings()
    if hasattr(policy, "get_input_embeddings"):
        return policy.get_input_embeddings()
    raise AttributeError("Could not locate SmolVLM2 text input embedding table on policy")


def _build_probe_batches(
    config: Any,
    image_paths: Sequence[Path] | None,
    torch_mod: Any,
    smoke_mod: Any,
) -> tuple[list[dict[str, Any]], str]:
    """Create one or more probe observations (from ``--image-pair`` or deterministic synthetic batch)."""
    if smoke_mod is not None:
        base_synth = smoke_mod.synthetic_batch(config, torch_mod)
    else:
        gen = torch_mod.Generator().manual_seed(0)
        base_synth = {}
        for key, feat in config.input_features.items():
            shape = tuple(feat.shape)
            base_synth[key] = torch_mod.rand(shape, generator=gen) if key.startswith("observation.images.") else torch_mod.zeros(shape)
        base_synth["task"] = "pick up the glue stick"
    if not image_paths:
        return [base_synth], "synthetic (smoke.synthetic_batch, seed=0)"

    from PIL import Image

    batches: list[dict[str, Any]] = []
    cam_keys = sorted(k for k in config.input_features if k.startswith("observation.images."))
    for img_path in image_paths:
        obs = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in base_synth.items()}
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            for cam_key in cam_keys:
                _, h, w = tuple(config.input_features[cam_key].shape)
                resized = rgb.resize((w, h))
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                obs[cam_key] = torch_mod.from_numpy(arr.transpose(2, 0, 1).copy())
        batches.append(obs)
    names = ", ".join(p.name for p in image_paths)
    return batches, f"real image(s): {names}"


def _analyze_embeddings_and_actions(
    glue_prompts: Sequence[str],
    block_prompts: Sequence[str],
    *,
    device: str = "cpu",
    image_pair: Sequence[Path] | None = None,
    repo: str | None = None,
    revision: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Run Signal 2 (SmolVLM2 tokenizer) + Signal 3 (embeddings & zero-shot action deltas on smolvla_base)."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer

    smoke_mod = _load_smoke_module()
    eff_repo = repo or (smoke_mod.MODEL_REPO if smoke_mod else "lerobot/smolvla_base")
    eff_rev = revision if revision is not None else (
        smoke_mod.MODEL_REVISION if smoke_mod else "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    )

    config = PreTrainedConfig.from_pretrained(eff_repo, revision=eff_rev)
    config.device = device
    config.load_vlm_weights = False
    policy = SmolVLAPolicy.from_pretrained(eff_repo, config=config, revision=eff_rev, strict=True)
    policy.eval()
    preprocess, postprocess = make_pre_post_processors(
        config,
        pretrained_path=eff_repo,
        pretrained_revision=eff_rev,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    tokenizer = AutoTokenizer.from_pretrained(config.vlm_model_name)
    all_prompts = list(dict.fromkeys([*glue_prompts, *block_prompts]))
    token_report = analyze_tokenization(all_prompts, tokenizer)

    # Mean-pooled token embeddings from SmolVLM2 embedding table
    embed_layer = _get_text_embeddings(policy)
    embed_device = next(embed_layer.parameters()).device
    prompt_embs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for prompt in all_prompts:
            tok_ids = token_report[prompt]["token_ids"]
            if not tok_ids:
                raise ValueError(f"Tokenizer returned zero tokens for prompt {prompt!r}")
            ids = torch.tensor([tok_ids], dtype=torch.long, device=embed_device)
            emb = embed_layer(ids).float().mean(dim=1).squeeze(0).cpu().numpy()
            prompt_embs[prompt] = emb

    # Zero-shot action chunks under fixed image(s) + state + noise
    probe_batches, input_desc = _build_probe_batches(config, image_pair, torch, smoke_mod)
    noise = torch.randn(
        (1, config.chunk_size, config.max_action_dim),
        generator=torch.Generator().manual_seed(0),
    )

    chunks_by_prompt: dict[str, list[np.ndarray]] = {p: [] for p in all_prompts}
    for base_obs in probe_batches:
        for prompt in all_prompts:
            raw = {**base_obs, "task": prompt}
            batch = preprocess(raw)
            policy.reset()
            with torch.inference_mode():
                raw_chunk = policy.predict_action_chunk(dict(batch), noise=noise.clone())
            chunk = postprocess(raw_chunk).detach().float().cpu().numpy()
            chunks_by_prompt[prompt].append(chunk)

    pair_separation: dict[str, dict[str, Any]] = {}
    for g_prompt in glue_prompts:
        for b_prompt in block_prompts:
            cos_sim = cosine_similarity(prompt_embs[g_prompt], prompt_embs[b_prompt])
            l2_list, mae_list, max_list = [], [], []
            for c_g, c_b in zip(chunks_by_prompt[g_prompt], chunks_by_prompt[b_prompt]):
                diff = c_g - c_b
                l2_list.append(float(np.linalg.norm(diff)))
                mae_list.append(float(np.mean(np.abs(diff))))
                max_list.append(float(np.max(np.abs(diff))))
            pair_key = f"{g_prompt} || {b_prompt}"
            pair_separation[pair_key] = {
                "glue_prompt": g_prompt,
                "block_prompt": b_prompt,
                "embedding_cosine_sim": round(cos_sim, 5),
                "embedding_separation": round(1.0 - cos_sim, 5),
                "action_l2_delta": round(float(np.mean(l2_list)), 5),
                "action_mean_abs_delta": round(float(np.mean(mae_list)), 5),
                "action_max_abs_delta": round(float(np.mean(max_list)), 5),
                "num_probe_observations": len(probe_batches),
            }

    model_meta = {
        "repo": eff_repo,
        "revision": eff_rev,
        "vlm_model_name": getattr(config, "vlm_model_name", "unknown"),
        "device": device,
        "probe_input": input_desc,
    }
    return token_report, pair_separation, model_meta


def rank_prompt_pairs(
    glue_prompts: Sequence[str],
    block_prompts: Sequence[str],
    alignment_by_prompt: Mapping[str, Mapping[str, Any]],
    *,
    token_by_prompt: Mapping[str, Mapping[str, Any]] | None = None,
    pair_separation: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Rank every ``(glue_prompt, block_prompt)`` pair by stack alignment, tokenizer efficiency, and separation."""
    # Normalize action_l2_delta and embedding_separation across candidate pairs for fair weighting
    l2_vals = [float(v["action_l2_delta"]) for v in (pair_separation or {}).values()]
    sep_vals = [float(v["embedding_separation"]) for v in (pair_separation or {}).values()]
    max_l2 = max(l2_vals) if l2_vals and max(l2_vals) > 0 else 1.0
    max_sep = max(sep_vals) if sep_vals and max(sep_vals) > 0 else 1.0

    ranked: list[dict[str, Any]] = []
    for g in glue_prompts:
        for b in block_prompts:
            ag = alignment_by_prompt[g]
            ab = alignment_by_prompt[b]
            pair_align = 0.5 * (float(ag["alignment_score"]) + float(ab["alignment_score"]))
            config_changes = list(ag["changes_needed"]) + list(ab["changes_needed"])

            # Token efficiency score in (0, 1]: 1.0 when subword_ratio == 1.0, decays with fragmentation
            tok_score: float | None = None
            total_tokens: int | None = None
            if token_by_prompt and g in token_by_prompt and b in token_by_prompt:
                tg, tb = token_by_prompt[g], token_by_prompt[b]
                avg_ratio = 0.5 * (float(tg["subword_ratio"]) + float(tb["subword_ratio"]))
                tok_score = round(1.0 / max(1.0, avg_ratio), 4)
                total_tokens = int(tg["token_count"]) + int(tb["token_count"])

            pair_key = f"{g} || {b}"
            sep_info = (pair_separation or {}).get(pair_key)
            emb_cos = sep_info["embedding_cosine_sim"] if sep_info else None
            emb_sep = sep_info["embedding_separation"] if sep_info else None
            act_l2 = sep_info["action_l2_delta"] if sep_info else None
            act_max = sep_info["action_max_abs_delta"] if sep_info else None

            # Weighted composite score:
            #   55% stack alignment (avoids runtime/parser mismatch bugs),
            #   15% tokenizer efficiency,
            #   15% embedding separation,
            #   15% zero-shot action-chunk separation.
            if sep_info is not None and tok_score is not None:
                composite = (
                    0.55 * pair_align
                    + 0.15 * tok_score
                    + 0.15 * (float(emb_sep) / max_sep)
                    + 0.15 * (float(act_l2) / max_l2)
                )
            elif tok_score is not None:
                composite = 0.75 * pair_align + 0.25 * tok_score
            else:
                composite = pair_align

            ranked.append({
                "glue_prompt": g,
                "block_prompt": b,
                "composite_score": round(float(composite), 4),
                "stack_alignment_score": round(pair_align, 4),
                "zero_config_changes": len(config_changes) == 0,
                "config_changes_needed": config_changes,
                "token_efficiency_score": tok_score,
                "total_tokens": total_tokens,
                "embedding_cosine_sim": emb_cos,
                "embedding_separation": emb_sep,
                "action_l2_delta": act_l2,
                "action_max_abs_delta": act_max,
            })

    ranked.sort(
        key=lambda r: (
            r["composite_score"],
            1 if r["zero_config_changes"] else 0,
            r["action_l2_delta"] if r["action_l2_delta"] is not None else -1.0,
        ),
        reverse=True,
    )
    return ranked


def render_probe_markdown(report: Mapping[str, Any]) -> str:
    """Render a clear Markdown report recommending the best command pair."""
    ranked = report.get("ranked_pairs", [])
    best = ranked[0] if ranked else None
    lines = [
        "# Numbat Pick Command Prompt Probe",
        "",
    ]
    if best is not None:
        lines.extend([
            "## Recommendation",
            "",
            f"- **Recommended pair:** `\"{best['glue_prompt']}\"` + `\"{best['block_prompt']}\"`",
            f"- **Composite score:** `{best['composite_score']:.4f}` "
            f"(stack alignment: `{best['stack_alignment_score']:.2f}`, zero config edits: `{best['zero_config_changes']}`)",
        ])
        if best.get("embedding_cosine_sim") is not None:
            lines.append(
                f"- **Zero-shot SmolVLA signal:** embedding cosine `{best['embedding_cosine_sim']:.4f}`, "
                f"action L2 delta `{best['action_l2_delta']:.4f}`, max abs delta `{best['action_max_abs_delta']:.4f}`"
            )
        if best.get("config_changes_needed"):
            lines.append("- **Required config edits:** " + "; ".join(best["config_changes_needed"]))
        else:
            lines.append(
                "- **Stack compatibility:** Exact match with `config/objects.yaml` (`pick_instruction` + `synonyms`), "
                "`vla_adapter`, `session_runner`, and `laptop/parser` with zero config changes."
            )
        lines.append("")

    # Signal 1 table
    lines.extend([
        "## Signal 1 — Stack Alignment (`config/objects.yaml`)",
        "",
        "| Class | Candidate Prompt | Exact `pick_instruction` | Parser Synonym Match | Config Change Needed | Score |",
        "|---|---|---:|---:|---|---:|",
    ])
    for entry in report.get("stack_alignment", {}).values():
        need = "No" if not entry["requires_config_change"] else "; ".join(entry["changes_needed"])
        lines.append(
            f"| `{entry['target_class']}` | `{entry['prompt']}` | "
            f"{'Yes' if entry['exact_pick_instruction_match'] else 'No'} | "
            f"{'Yes' if entry['matches_parser_synonym'] else 'No'} | {need} | {entry['alignment_score']:.2f} |"
        )
    lines.append("")

    # Signal 2 table
    tok_map = report.get("tokenization") or {}
    if tok_map:
        lines.extend([
            "## Signal 2 — SmolVLM2 Tokenizer Efficiency",
            "",
            "| Prompt | Tokens | Words | Subword Ratio | Fragmented Words |",
            "|---|---:|---:|---:|---|",
        ])
        for prompt, info in tok_map.items():
            frag = ", ".join(f"{w} ({n})" for w, n in info["fragmented_words"].items()) or "none"
            lines.append(
                f"| `{prompt}` | {info['token_count']} | {info['word_count']} | "
                f"{info['subword_ratio']:.2f} | {frag} |"
            )
        lines.append("")

    # Signal 3 & Combined Ranking
    lines.extend([
        "## Pairwise Ranking (All Signals)",
        "",
        "| Rank | Glue Stick Prompt | Small Block Prompt | Stack Align | Zero Edits | Total Tokens | Emb Cos Sim | Action L2 Δ | Action Max Δ | Composite |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for idx, row in enumerate(ranked, start=1):
        toks = str(row["total_tokens"]) if row["total_tokens"] is not None else "—"
        cos = f"{row['embedding_cosine_sim']:.4f}" if row["embedding_cosine_sim"] is not None else "—"
        l2 = f"{row['action_l2_delta']:.4f}" if row["action_l2_delta"] is not None else "—"
        mx = f"{row['action_max_abs_delta']:.4f}" if row["action_max_abs_delta"] is not None else "—"
        lines.append(
            f"| {idx} | `{row['glue_prompt']}` | `{row['block_prompt']}` | {row['stack_alignment_score']:.2f} | "
            f"{'Yes' if row['zero_config_changes'] else 'No'} | {toks} | {cos} | {l2} | {mx} | **{row['composite_score']:.4f}** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_prompt_probe(
    out_dir: Path | str,
    *,
    glue_prompts: Sequence[str] = DEFAULT_GLUE_PROMPTS,
    block_prompts: Sequence[str] = DEFAULT_BLOCK_PROMPTS,
    config_dir: Path | str | None = None,
    device: str = "cpu",
    image_pair: Sequence[Path] | None = None,
    use_model: bool = True,
) -> dict[str, Any]:
    """Execute the prompt comparison probe and save ``prompt_probe.json`` and ``prompt_probe.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    objects_cfg = load_objects_yaml(config_dir)

    alignment: dict[str, dict[str, Any]] = {}
    for p in glue_prompts:
        alignment[p] = score_stack_alignment(p, "glue_stick", objects_cfg)
    for p in block_prompts:
        alignment[p] = score_stack_alignment(p, "small_block", objects_cfg)

    token_report: dict[str, dict[str, Any]] | None = None
    pair_sep: dict[str, dict[str, Any]] | None = None
    model_meta: dict[str, Any] | None = None
    if use_model:
        token_report, pair_sep, model_meta = _analyze_embeddings_and_actions(
            glue_prompts,
            block_prompts,
            device=device,
            image_pair=image_pair,
        )

    ranked = rank_prompt_pairs(
        glue_prompts,
        block_prompts,
        alignment,
        token_by_prompt=token_report,
        pair_separation=pair_sep,
    )

    report: dict[str, Any] = {
        "glue_prompts": list(glue_prompts),
        "block_prompts": list(block_prompts),
        "model_probe": model_meta,
        "stack_alignment": alignment,
        "tokenization": token_report,
        "pairwise_separation": pair_sep,
        "ranked_pairs": ranked,
        "recommendation": ranked[0] if ranked else None,
    }
    (out / "prompt_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "prompt_probe.md").write_text(render_probe_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("outputs/prompt_probe"))
    parser.add_argument("--device", default="cpu", help="cpu | cuda | cuda:N")
    parser.add_argument("--config-dir", type=Path, default=None, help="Override config/ directory")
    parser.add_argument(
        "--glue-prompts",
        nargs="+",
        default=list(DEFAULT_GLUE_PROMPTS),
        help="Candidate pick commands for glue_stick",
    )
    parser.add_argument(
        "--block-prompts",
        nargs="+",
        default=list(DEFAULT_BLOCK_PROMPTS),
        help="Candidate pick commands for small_block",
    )
    parser.add_argument(
        "--image-pair",
        type=Path,
        nargs="+",
        default=None,
        help="Optional real scene image path(s) to condition zero-shot SmolVLA action comparison",
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Skip SmolVLA download/inference and score Signal 1 (stack alignment) only",
    )
    args = parser.parse_args(argv)

    report = run_prompt_probe(
        args.out,
        glue_prompts=args.glue_prompts,
        block_prompts=args.block_prompts,
        config_dir=args.config_dir,
        device=args.device,
        image_pair=args.image_pair,
        use_model=not args.no_model,
    )
    print(render_probe_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
