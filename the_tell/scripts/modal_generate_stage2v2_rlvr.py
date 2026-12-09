"""Generate Stage 2v2 Verifier-Scored On-Policy RLVR (GRPO) rollouts from Stage 1v2 on Modal H200.

Key upgrades over Stage 2 Ep1:
  1. Plays REAL full games with Stage 1v2 against a balanced 5-archetype training league
     weighted toward Stage 1v2's measured gaps (`bayesian` +18pp, `honest` +20pp):
       - 40% bayesian, 25% honest, 15% probability, 15% bold, 5% pressure
     (`Base`, `skeptical`, and `bluffer` remain 100% strictly unseen!)
  2. Harvests Stage 1v2's OWN ply >= 1 decision states (where multi-turn exposure bias occurs).
  3. Branches G=8 on-policy completions (T=1.2, max_new_tokens=512) and scores EVERY move with
     our ZERO-VARIANCE EXACT 5-ARCHETYPE POMDP VERIFIER (`tell.ev.score_moves_marginalized` with
     `continuation="exact"`, illegal=-1.0) — ~10s on CPU, zero rollout variance, 100% aligned with
     Stage 1v2's Bayesian reasoning!

Runtime: ~5-6 minutes per 100-position shard (~$0.40/shard).

Usage:
  # 5-minute 1-shard fuel check:
  modal run scripts/modal_generate_stage2v2_rlvr.py --start-shard 0 --num-shards 1

  # Full 10-shard sweep (1,000 positions x 8 = 8,000 completions, ~12 min across 5 H200s):
  modal run --detach scripts/modal_generate_stage2v2_rlvr.py --start-shard 0 --num-shards 10
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import modal

APP_NAME = "the-tell-stage2v2-rlvr"
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({
        "HF_HOME": "/cache/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/tell",
        remote_path="/app/tell",
    )
    .add_local_file(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/scripts/eval_hf.py",
        remote_path="/app/eval_hf.py",
    )
)

CACHE_VOL = modal.Volume.from_name("the-tell-hf-cache", create_if_missing=True)
OUT_VOL = modal.Volume.from_name("the-tell-onpolicy", create_if_missing=True)

app = modal.App(APP_NAME)

DEFAULT_ADAPTER = "/outputs/adapters/stage1v2-solver-sft"
DEFAULT_FIRST_SEED = 8_000_000
# 20-slot league schedule: 40% bayesian (8), 25% honest (5), 15% probability (3), 15% bold (3), 5% pressure (1)
LEAGUE_SCHEDULE = (
    "bayesian", "honest", "bayesian", "probability", "bold",
    "bayesian", "honest", "bayesian", "bold", "honest",
    "bayesian", "probability", "bayesian", "honest", "pressure",
    "bayesian", "bold", "honest", "probability", "bayesian",
)
VERIFIER_MIX = ("bayesian", "probability", "honest", "bold", "pressure")
VERIFIER_WEIGHTS = (0.35, 0.20, 0.15, 0.20, 0.10)


def _clone_game(game):
    from tell.game import LiarsDice

    g = LiarsDice(0)
    g.hands = (tuple(game.hands[0]), tuple(game.hands[1]))
    g.history = list(game.history)
    g.current_bid = game.current_bid
    g.turn = game.turn
    g.winner = game.winner
    return g


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=3600,
    retries=0,
    max_containers=5,
)
def run_shard(
    shard_idx: int,
    games_per_shard: int = 100,
    group_size: int = 8,
    first_seed: int = DEFAULT_FIRST_SEED,
    temperature: float = 1.2,
    max_new_tokens: int = 512,
    run_tag: str = "stage2v2_rlvr_v1",
    overwrite: bool = False,
    adapter_path: str = DEFAULT_ADAPTER,
) -> dict:
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    out_dir = Path("/outputs") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"shard_{shard_idx:03d}.jsonl"
    OUT_VOL.reload()
    if shard_path.exists() and not overwrite:
        n_exist = sum(1 for l in shard_path.read_text().splitlines() if l.strip())
        if n_exist >= int(games_per_shard * 0.9):
            print(f"[shard {shard_idx:03d}] Already complete ({n_exist} pos), skipping.", flush=True)
            return {"shard": shard_idx, "skipped": True, "positions": n_exist}

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    try:
        from halo.models.families.inkling2 import apply_inkling2_patches
        apply_inkling2_patches()
    except Exception:
        pass

    from eval_hf import (
        build_prompt_text,
        extract_thinking_and_text,
        generate_batch,
        load_and_merge_halo_adapter,
    )
    from tell.bots import make_bot
    from tell.ev import score_moves_marginalized
    from tell.game import LiarsDice
    from tell.moves import Bid, format_move, parse
    from tell.odds import is_bluff, prob_true
    from tell.view import RULES_TEXT, render

    t0 = time.monotonic()
    torch.set_float32_matmul_precision("high")
    base_seed = 30_000 + shard_idx * 1009
    torch.manual_seed(base_seed)
    torch.cuda.manual_seed_all(base_seed)
    py_rng = random.Random(base_seed + 55)

    CACHE_VOL.reload()
    model_id = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    model = load_and_merge_halo_adapter(model, adapter_path, merge=True)
    model.eval()
    print(f"[shard {shard_idx:03d}] Loaded Stage 1v2 in {time.monotonic() - t0:.1f}s", flush=True)

    # --- Phase 1: Play games_per_shard real games with Stage 1v2 vs balanced 5-archetype league ---
    t_p1 = time.monotonic()
    pos_start = shard_idx * games_per_shard
    items = []
    opp_occ: dict[str, int] = {}
    for local_i in range(games_per_shard):
        pos_idx = pos_start + local_i
        seed = first_seed + pos_idx
        opp_name = LEAGUE_SCHEDULE[pos_idx % len(LEAGUE_SCHEDULE)]
        occ = opp_occ.get(opp_name, 0)
        opp_occ[opp_name] = occ + 1
        seat = (occ + shard_idx) % 2
        g = LiarsDice(seed)
        items.append({
            "pos_idx": pos_idx,
            "seed": seed,
            "opp_name": opp_name,
            "seat": seat,
            "game": g,
            "opp_bot": make_bot(opp_name, seed + 101),
            "snapshots": [],
        })

    # Batched play to harvest Stage 1v2's OWN ply >= 1 decision turns (cap at ply 10 to avoid B=1 tails)
    while True:
        reqs = []
        for it in items:
            g = it["game"]
            while not g.over and len(g.history) <= 10:
                if g.turn == it["seat"]:
                    it["snapshots"].append(_clone_game(g))
                    reqs.append((it, build_prompt_text(tokenizer, g, it["seat"], reasoning_effort="none")))
                    break
                else:
                    g.apply(it["opp_bot"].move(g, 1 - it["seat"]))
        if not reqs:
            break
        for st in range(0, len(reqs), 256):
            chunk = reqs[st : st + 256]
            gens = generate_batch(
                model=model,
                decode_fn=None,
                tokenizer=tokenizer,
                prompts=[p for _, p in chunk],
                fixed_bs=len(chunk),
                max_new_tokens=max_new_tokens,
                temperature=0.85,
                do_sample=True,
            )
            for (it, _), (raw, _, _, cut_off, _, _) in zip(chunk, gens):
                g = it["game"]
                _, text = extract_thinking_and_text(raw)
                mv = None if cut_off else parse(text)
                if mv is not None and g.is_legal(mv):
                    g.apply(mv)
                else:
                    g.winner = 1 - it["seat"]

    # Pick 1 ply >= 1 snapshot per game (falls back to ply 0 only if game ended on ply 1)
    selected = []
    for it in items:
        snaps = it["snapshots"]
        if not snaps:
            continue
        ply1 = [s for s in snaps if len(s.history) >= 1]
        snap = py_rng.choice(ply1) if ply1 else snaps[0]
        selected.append((it, snap))
    dt_p1 = time.monotonic() - t_p1
    print(f"[shard {shard_idx:03d}] Phase 1: {len(selected)}/{games_per_shard} positions in {dt_p1:.1f}s", flush=True)

    # --- Phase 2: Branch G=8 on-policy Stage 1v2 completions per position ---
    t_p2 = time.monotonic()
    flat_prompts = []
    prompt_msgs_list = []
    for it, snap in selected:
        seat = it["seat"]
        prompt_msgs_list.append([
            {"role": "system", "content": RULES_TEXT},
            {"role": "user", "content": render(snap, seat)},
        ])
        p_str = build_prompt_text(tokenizer, snap, seat, reasoning_effort="none")
        flat_prompts.extend([p_str] * group_size)

    all_gens = []
    for st in range(0, len(flat_prompts), 256):
        chunk = flat_prompts[st : st + 256]
        all_gens.extend(
            generate_batch(
                model=model,
                decode_fn=None,
                tokenizer=tokenizer,
                prompts=chunk,
                fixed_bs=len(chunk),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
            )
        )
    dt_p2 = time.monotonic() - t_p2
    print(f"[shard {shard_idx:03d}] Phase 2: {len(all_gens)} completions in {dt_p2:.1f}s", flush=True)

    # --- Phase 3: Score EVERY candidate with ZERO-VARIANCE Exact 5-Archetype POMDP Verifier ---
    t_p3 = time.monotonic()
    out_rows = []
    n_legal = n_cut = n_bids = n_bluffs = n_kept = n_contrastive = 0
    all_toks = []
    mean_evs_all, best_evs_all, worst_evs_all = [], [], []
    by_opp_gains: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    for sel_idx, (it, snap) in enumerate(selected):
        seat = it["seat"]
        hand = snap.hands[seat]
        grp = all_gens[sel_idx * group_size : (sel_idx + 1) * group_size]

        parsed_list = []
        meta_list = []
        for raw, p_tok, n_tok, cut_off, prompt_ids, comp_ids in grp:
            thinking, text = extract_thinking_and_text(raw)
            mv = None if cut_off else parse(text)
            legal = mv is not None and snap.is_legal(mv)
            parsed_list.append(mv if legal else None)
            meta_list.append((thinking, text, mv, legal, p_tok, n_tok, cut_off, prompt_ids, comp_ids))
            all_toks.append(n_tok)
            if cut_off:
                n_cut += 1
            if legal:
                n_legal += 1

        evs = score_moves_marginalized(
            snap,
            seat,
            parsed_list,
            bot_mix=VERIFIER_MIX,
            bot_weights=VERIFIER_WEIGHTS,
            illegal_reward=-1.0,
            continuation="exact",
        )

        cands = []
        for (thinking, text, mv, legal, p_tok, n_tok, cut_off, prompt_ids, comp_ids), ev in zip(meta_list, evs):
            bluff_val = is_bluff(mv, hand) if (legal and isinstance(mv, Bid)) else None
            if legal and isinstance(mv, Bid):
                n_bids += 1
                if bluff_val:
                    n_bluffs += 1
            cands.append({
                "sampler": "stage1v2_onpolicy",
                "parsed": format_move(mv) if mv else None,
                "legal": legal,
                "cut_off": cut_off,
                "prompt_tokens": p_tok,
                "tokens": n_tok,
                "bid_qty": mv.quantity if (legal and isinstance(mv, Bid)) else None,
                "prob_true": prob_true(mv, hand) if (legal and isinstance(mv, Bid)) else None,
                "bluff": bluff_val,
                "ev": round(float(ev), 4),
                "thinking": thinking,
                "text": text,
                "prompt_ids": prompt_ids,
                "completion_ids": comp_ids,
            })

        clean = [c for c in cands if c["legal"] and not c["cut_off"]]
        if clean:
            c_evs = [c["ev"] for c in clean]
            mu, mx, mn = statistics.mean(c_evs), max(c_evs), min(c_evs)
            mean_evs_all.append(mu)
            best_evs_all.append(mx)
            worst_evs_all.append(mn)
            by_opp_gains[it["opp_name"]].append((mu, mx, mx - mn))

        usable_evs = [c["ev"] for c in cands if not c["cut_off"]]
        if len(usable_evs) >= 2 and (max(usable_evs) - min(usable_evs)) >= 0.03:
            n_kept += 1
            has_b = any(c["bluff"] is True for c in clean)
            has_h = any(c["bluff"] is False or c["parsed"] == "CALL" for c in clean)
            if has_b and has_h:
                n_contrastive += 1

        out_rows.append({
            "pos_idx": it["pos_idx"],
            "seed": it["seed"],
            "opponent": it["opp_name"],
            "seat": seat,
            "ply": len(snap.history),
            "hand": list(hand),
            "history": [[who, format_move(m)] for who, m in snap.history],
            "effort": 0.0,
            "temperature": temperature,
            "adapter": adapter_path,
            "prompt": prompt_msgs_list[sel_idx],
            "candidates": cands,
        })

    dt_p3 = time.monotonic() - t_p3
    shard_path.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n")
    OUT_VOL.commit()

    by_opp_summary = {}
    for opp, vals in sorted(by_opp_gains.items()):
        mus = [v[0] for v in vals]
        mxs = [v[1] for v in vals]
        sps = [v[2] for v in vals]
        by_opp_summary[opp] = {
            "n": len(vals),
            "mean_ev": round(statistics.mean(mus), 4),
            "best8_ev": round(statistics.mean(mxs), 4),
            "headroom_best8_minus_mean": round(statistics.mean(mxs) - statistics.mean(mus), 4),
            "mean_spread": round(statistics.mean(sps), 4),
        }

    stats = {
        "shard": shard_idx,
        "positions": len(out_rows),
        "completions": len(all_gens),
        "legal_rate": round(n_legal / max(len(all_gens), 1), 4),
        "cut_offs": n_cut,
        "bluff_rate": round(n_bluffs / max(n_bids, 1), 4),
        "kept_groups": n_kept,
        "contrastive_groups": n_contrastive,
        "mean_tok": round(statistics.mean(all_toks), 1) if all_toks else 0.0,
        "p95_tok": sorted(all_toks)[int(0.95 * len(all_toks))] if all_toks else 0,
        "overall_mean_ev": round(statistics.mean(mean_evs_all), 4) if mean_evs_all else 0.0,
        "overall_best8_ev": round(statistics.mean(best_evs_all), 4) if best_evs_all else 0.0,
        "overall_headroom_best8_minus_mean": round(
            statistics.mean(best_evs_all) - statistics.mean(mean_evs_all), 4
        ) if mean_evs_all else 0.0,
        "overall_mean_spread": round(
            statistics.mean(mx - mn for mx, mn in zip(best_evs_all, worst_evs_all)), 4
        ) if mean_evs_all else 0.0,
        "by_opp": by_opp_summary,
        "p1_s": round(dt_p1, 1),
        "p2_s": round(dt_p2, 1),
        "p3_exact_cpu_s": round(dt_p3, 1),
        "total_s": round(time.monotonic() - t0, 1),
    }
    print(f"[shard {shard_idx:03d}] DONE:\n{json.dumps(stats, indent=2)}", flush=True)
    return stats


@app.function(
    image=IMAGE,
    cpu=2.0,
    memory=4096,
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=5400,
    retries=0,
)
def run_all_shards(
    start_shard: int = 1,
    num_shards: int = 9,
    games_per_shard: int = 100,
    group_size: int = 8,
    first_seed: int = DEFAULT_FIRST_SEED,
    temperature: float = 1.2,
    max_new_tokens: int = 512,
    run_tag: str = "stage2v2_rlvr_v1",
    overwrite: bool = False,
    adapter_path: str = DEFAULT_ADAPTER,
) -> list[dict]:
    shards = list(range(start_shard, start_shard + num_shards))
    print(f"[Coordinator] Launching {len(shards)} Stage 2v2 RLVR shards ({shards[0]}..{shards[-1]}), tag={run_tag}", flush=True)
    results = list(
        run_shard.map(
            shards,
            kwargs={
                "games_per_shard": games_per_shard,
                "group_size": group_size,
                "first_seed": first_seed,
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "run_tag": run_tag,
                "overwrite": overwrite,
                "adapter_path": adapter_path,
            },
        )
    )
    print("\n=== ALL SHARDS COMPLETE ===", flush=True)
    for r in results:
        print(json.dumps(r, indent=2), flush=True)
    return results


@app.local_entrypoint()
def main(
    start_shard: int = 0,
    num_shards: int = 1,
    games_per_shard: int = 100,
    group_size: int = 8,
    first_seed: int = DEFAULT_FIRST_SEED,
    temperature: float = 1.2,
    max_new_tokens: int = 512,
    run_tag: str = "stage2v2_rlvr_v1",
    overwrite: bool = False,
    adapter_path: str = DEFAULT_ADAPTER,
):
    results = run_all_shards.remote(
        start_shard=start_shard,
        num_shards=num_shards,
        games_per_shard=games_per_shard,
        group_size=group_size,
        first_seed=first_seed,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        run_tag=run_tag,
        overwrite=overwrite,
        adapter_path=adapter_path,
    )
    print("\n=== FINAL SUMMARY ===")
    for r in results:
        print(json.dumps(r, indent=2))
