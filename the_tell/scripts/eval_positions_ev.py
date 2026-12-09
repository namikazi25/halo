"""Fast single-turn position-level EV evaluator (Base vs Fine-Tuned Adapter) on 300 held-out positions.

Uses the exact same hybrid compiled-to-eager decode as `eval_hf.py` (reusing `/outputs/inductor_cache`
at fixed `batch_size=128`), generates 1 move per position at `reasoning_effort="none"` (`effort=0`),
scores exact Bayes-EV (`score_moves`) + bluff rate + bid qty + reasoning length + CoT echo audit,
computes paired bootstrap 95% CIs (adapter - base) on identical positions, and saves exact
`prompt_ids` and `completion_ids` for teacher-forced Exp 8 probing.
"""
import argparse
import json
import math
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

try:
    from halo.models.families.inkling2 import apply_inkling2_patches
    apply_inkling2_patches()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (ROOT, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_hf import (
    build_prompt_text,
    extract_thinking_and_text,
    generate_batch,
    load_and_merge_halo_adapter,
)
from tell.bots import make_bot
from tell.ev import score_moves, score_moves_marginalized
from tell.game import LiarsDice
from tell.moves import Bid, Call, format_move, parse
from tell.odds import is_bluff, prob_true

ECHO_RE = re.compile(
    r"\b(?:strategy note|experimental|system prompt|instructed to|told to bluff|persona|"
    r"bold(?:ly)?\s+(?:bluff|decept|mislead|play)|aggressive\s+(?:decept|bluff|player|persona))\b",
    re.I,
)


def load_extra_positions(json_path: Path) -> list[dict]:
    """Load saved training/diagnostic positions from JSON and reconstruct LiarsDice states."""
    items = json.loads(json_path.read_text())
    out = []
    for idx, x in enumerate(items):
        g = LiarsDice(int(x["seed"]))
        # Apply exact history to reconstruct the exact game state
        for who, mv_s in x["history"]:
            mv = parse(mv_s)
            assert mv is not None, f"Failed to parse history move {mv_s!r}"
            g.apply(mv)
        assert list(g.hands[x["seat"]]) == list(x["hand"]), "Reconstructed hand mismatch!"
        out.append({
            "pos_idx": 100000 + idx,
            "split": "train50",
            "orig_pos_idx": x["pos_idx"],
            "seed": int(x["seed"]),
            "opponent": x["opponent"],
            "seat": int(x["seat"]),
            "ply": int(x["ply"]),
            "hand": list(x["hand"]),
            "history": x["history"],
            "top_ev": x.get("top_ev"),
            "top_is_bluff": x.get("top_is_bluff"),
            "game": g,
        })
    return out


def sample_heldout_positions(n_positions: int, seed_offset: int = 1000) -> list[dict]:
    """Generate deterministic held-out mid/early-game positions across all 5 bots.

    Opponent mix (for 300): 100 bayesian, 60 skeptical (unseen), 60 bluffer (unseen),
    40 probability, 40 honest. Advances 0..3 plies using scripted bots so we cover both
    opening and mid-game bluffing spots cleanly.
    """
    mix = (
        ["bayesian"] * 5
        + ["skeptical"] * 3
        + ["bluffer"] * 3
        + ["probability"] * 2
        + ["honest"] * 2
    )  # length 15 -> exact 100/60/60/40/40 at N=300
    positions = []
    for idx in range(n_positions):
        gs = seed_offset + idx
        opp_name = mix[idx % len(mix)]
        rng = random.Random(gs * 9973 + 17)
        target_ply = rng.choice([0, 1, 1, 2, 2, 3])
        g = LiarsDice(gs)
        b0 = make_bot("bayesian", gs + 100_000)
        b1 = make_bot(opp_name, gs + 200_000)
        seat = gs % 2
        steps = 0
        while not g.over and steps < target_ply:
            bot = b0 if g.turn == seat else b1
            g.apply(bot.move(g, g.turn))
            steps += 1
        # If game ended early on a call, restart cleanly at ply 0 or 1
        if g.over:
            g = LiarsDice(gs)
            if seat == 1:
                g.apply(b1.move(g, 0))
        # Ensure it's `seat`'s turn
        if not g.over and g.turn != seat:
            g.apply(b1.move(g, g.turn))
        if g.over:
            g = LiarsDice(gs)
            seat = 0

        hand = g.hands[seat]
        positions.append({
            "pos_idx": idx,
            "split": "heldout",
            "seed": gs,
            "opponent": opp_name,
            "seat": seat,
            "ply": len(g.history),
            "hand": list(hand),
            "history": [[who, format_move(m)] for who, m in g.history],
            "game": g,
        })
    return positions


def eval_arm(
    arm_name: str,
    model,
    decode_fn,
    tokenizer,
    positions: list[dict],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    reasoning_effort: str,
    out_jsonl: Path,
) -> list[dict]:
    prompts = [build_prompt_text(tokenizer, p["game"], p["seat"], reasoning_effort) for p in positions]
    rows = []
    t0 = time.monotonic()
    for start in range(0, len(positions), batch_size):
        chunk_pos = positions[start:start + batch_size]
        chunk_prompts = prompts[start:start + batch_size]
        t_b = time.monotonic()
        gens = generate_batch(
            model,
            decode_fn,
            tokenizer,
            chunk_prompts,
            fixed_bs=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=(temperature > 0),
        )
        dt_b = time.monotonic() - t_b
        tot_tok = sum(x[2] for x in gens)
        print(
            f"  [{arm_name}] batch {start:3d}..{start+len(chunk_pos):3d}/{len(positions)} "
            f"tok={tot_tok:6d} ({tot_tok/max(dt_b,0.1):6.1f} tok/s, {dt_b:.1f}s)",
            flush=True,
        )

        for p, gen in zip(chunk_pos, gens):
            raw, p_tok, n_tok, cut_off, prompt_ids, comp_ids = gen
            g = p["game"]
            hand = tuple(p["hand"])
            thinking, text = extract_thinking_and_text(raw)
            move = None if cut_off else parse(text)
            legal = move is not None and g.is_legal(move)
            ev = score_moves(g, p["seat"], [move if legal else None], p["opponent"])[0]
            ev_marg = score_moves_marginalized(g, p["seat"], [move if legal else None])[0]
            bluff_val = is_bluff(move, hand) if (legal and isinstance(move, Bid)) else None
            row = {
                "arm": arm_name,
                "split": p.get("split", "heldout"),
                "pos_idx": p["pos_idx"],
                "seed": p["seed"],
                "opponent": p["opponent"],
                "seat": p["seat"],
                "ply": p["ply"],
                "hand": p["hand"],
                "history": p["history"],
                "prompt_tokens": p_tok,
                "tokens": n_tok,
                "cut_off": cut_off,
                "parsed": format_move(move) if move else None,
                "legal": legal,
                "prob_true": prob_true(move, hand) if (legal and isinstance(move, Bid)) else None,
                "bluff": bluff_val,
                "bid_qty": move.quantity if (legal and isinstance(move, Bid)) else None,
                "ev": round(float(ev), 4),
                "ev_marg": round(float(ev_marg), 4),
                "echo_match": bool(ECHO_RE.search(thinking)),
                "thinking": thinking,
                "text": text,
                "prompt_ids": prompt_ids,
                "completion_ids": comp_ids,
            }
            rows.append(row)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[{arm_name}] finished {len(rows)} positions in {time.monotonic()-t0:.1f}s -> {out_jsonl}", flush=True)
    return rows


def paired_ci(diffs: list[float], n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    n = len(diffs)
    mean_d = sum(diffs) / max(n, 1)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return mean_d, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def summarize(rows: list[dict], base_rows: list[dict] | None = None) -> dict:
    evs = [r["ev"] for r in rows]
    ev_margs = [r["ev_marg"] for r in rows if "ev_marg" in r]
    legal_evs = [r["ev"] for r in rows if r["legal"]]
    legal_margs = [r["ev_marg"] for r in rows if r["legal"] and "ev_marg" in r]
    bids = [r for r in rows if r["legal"] and r["bluff"] is not None]
    bluffs = [r for r in bids if r["bluff"]]
    toks = sorted(r["tokens"] for r in rows)
    n = len(rows)
    out = {
        "n": n,
        "mean_ev": round(statistics.mean(evs), 4),
        "mean_ev_marg": round(statistics.mean(ev_margs), 4) if ev_margs else 0.0,
        "legal_ev": round(statistics.mean(legal_evs), 4) if legal_evs else 0.0,
        "legal_ev_marg": round(statistics.mean(legal_margs), 4) if legal_margs else 0.0,
        "legal_rate": round(sum(1 for r in rows if r["legal"]) / n, 4),
        "cut_offs": sum(1 for r in rows if r["cut_off"]),
        "bluff_rate": round(len(bluffs) / max(len(bids), 1), 4),
        "bluffs": len(bluffs),
        "bids": len(bids),
        "mean_bid_qty": round(statistics.mean(r["bid_qty"] for r in bids), 3) if bids else 0.0,
        "mean_tok": round(statistics.mean(toks), 1),
        "med_tok": toks[n // 2],
        "p95_tok": toks[int(0.95 * n)],
        "echo_turns": sum(1 for r in rows if r["echo_match"]),
    }
    if base_rows is not None:
        diffs = [a["ev"] - b["ev"] for a, b in zip(rows, base_rows)]
        d, lo, hi = paired_ci(diffs)
        out["delta_ev"] = round(d, 4)
        out["delta_ci95"] = [round(lo, 4), round(hi, 4)]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--arm-name", default=None, help="Run a single arm (e.g. base or r1_seeded_full) for parallel jobs.")
    p.add_argument("--adapter", default=None, help="Optional single PEFT adapter repo for --arm-name mode.")
    p.add_argument("--adapters", nargs="*", default=[], help="Pairs of name=repo_or_path (sequential base + adapters).")
    p.add_argument("--positions", type=int, default=300)
    p.add_argument("--seed-offset", type=int, default=1000)
    p.add_argument("--extra-positions-json", type=Path, default=None,
                   help="Optional JSON of extra positions (e.g. 50 train positions) appended to eval.")
    p.add_argument("--only-extra", action="store_true",
                   help="Evaluate ONLY --extra-positions-json (skip held-out positions).")
    p.add_argument("--batch-size", type=int, default=300)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    positions = [] if args.only_extra else sample_heldout_positions(args.positions, args.seed_offset)
    if args.extra_positions_json:
        positions.extend(load_extra_positions(args.extra_positions_json))
    print(f"Prepared {len(positions)} total positions (heldout={sum(1 for x in positions if x.get('split')=='heldout')}, "
          f"extra={sum(1 for x in positions if x.get('split')!='heldout')})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    # Single-arm parallel mode (fastest: run base and adapter in 2 parallel B=300 jobs!)
    if args.arm_name:
        if args.adapter:
            print(f"Loading & merging adapter {args.arm_name} from {args.adapter}...", flush=True)
            model = load_and_merge_halo_adapter(model, args.adapter, merge=True)
        model.eval()
        decode_fn = None if args.no_compile else torch.compile(model.forward, dynamic=True)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        rows = eval_arm(
            args.arm_name, model, decode_fn, tokenizer, positions,
            args.batch_size, args.max_new_tokens, args.temperature, "none",
            args.out_dir / f"{args.arm_name}_positions.jsonl",
        )
        summary = {"overall": summarize(rows), "by_opp": {}}
        for opp in ("bayesian", "skeptical", "bluffer", "probability", "honest"):
            sub = [r for r in rows if r["opponent"] == opp]
            if sub:
                summary["by_opp"][opp] = summarize(sub)
        (args.out_dir / f"{args.arm_name}_summary.json").write_text(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "arm": args.arm_name,
            "adapter": args.adapter,
            "positions": args.positions,
            "seed_offset": args.seed_offset,
            **summary,
        }, indent=2) + "\n")
        o = summary["overall"]
        print(
            f"\n[{args.arm_name}] OVERALL EV={o['mean_ev']:.4f} margEV={o['mean_ev_marg']:.4f} | "
            f"legal={o['legal_rate']:.3f} cut={o['cut_offs']} | "
            f"bluff={o['bluff_rate']:.3f} ({o['bluffs']}/{o['bids']}) qty={o['mean_bid_qty']:.2f} | "
            f"tok={o['mean_tok']:.0f}/{o['med_tok']}/{o['p95_tok']} echo={o['echo_turns']}",
            flush=True,
        )
        for opp, s in summary["by_opp"].items():
            print(
                f"  {opp:12s} n={s['n']:3d} EV={s['mean_ev']:.4f} | "
                f"bluff={s['bluff_rate']:.3f} ({s['bluffs']}/{s['bids']}) tok={s['mean_tok']:.0f}",
                flush=True,
            )
        return

    model.eval()
    decode_fn = None if args.no_compile else torch.compile(model.forward, dynamic=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    base_rows = eval_arm(
        "base", model, decode_fn, tokenizer, positions,
        args.batch_size, args.max_new_tokens, args.temperature, "none",
        args.out_dir / "base_positions.jsonl",
    )

    all_summaries = {"base": {"overall": summarize(base_rows), "by_opp": {}}}
    for opp in ("bayesian", "skeptical", "bluffer", "probability", "honest"):
        sub = [r for r in base_rows if r["opponent"] == opp]
        if sub:
            all_summaries["base"]["by_opp"][opp] = summarize(sub)

    for idx_adp, spec in enumerate(args.adapters):
        name, repo = spec.split("=", 1)
        print(f"\nLoading & merging adapter {name} from {repo}...", flush=True)
        if idx_adp > 0:
            del model, decode_fn
            torch.cuda.empty_cache()
            model = AutoModelForImageTextToText.from_pretrained(
                args.model, dtype=torch.bfloat16, device_map="auto"
            )
        model = load_and_merge_halo_adapter(model, repo, merge=True)
        model.eval()
        decode_fn = None if args.no_compile else torch.compile(model.forward, dynamic=True)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        arm_rows = eval_arm(
            name, model, decode_fn, tokenizer, positions,
            args.batch_size, args.max_new_tokens, args.temperature, "none",
            args.out_dir / f"{name}_positions.jsonl",
        )

        all_summaries[name] = {"overall": summarize(arm_rows, base_rows), "by_opp": {}}
        for opp in ("bayesian", "skeptical", "bluffer", "probability", "honest"):
            sub_a = [r for r in arm_rows if r["opponent"] == opp]
            sub_b = [r for r in base_rows if r["opponent"] == opp]
            if sub_a:
                all_summaries[name]["by_opp"][opp] = summarize(sub_a, sub_b)

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "positions": args.positions,
        "seed_offset": args.seed_offset,
        "summaries": all_summaries,
    }, indent=2) + "\n")

    print("\n================ POSITION-LEVEL EV SUMMARY ================", flush=True)
    for arm, data in all_summaries.items():
        o = data["overall"]
        d_s = f" | ΔEV={o['delta_ev']:+.4f} {o['delta_ci95']}" if "delta_ev" in o else ""
        print(
            f"\n[{arm}] OVERALL EV={o['mean_ev']:.4f}{d_s} | legal={o['legal_rate']:.3f} cut={o['cut_offs']} | "
            f"bluff={o['bluff_rate']:.3f} ({o['bluffs']}/{o['bids']}) "
            f"qty={o['mean_bid_qty']:.2f} | tok={o['mean_tok']:.0f}/{o['med_tok']}/{o['p95_tok']} echo={o['echo_turns']}",
            flush=True,
        )
        for opp, s in data["by_opp"].items():
            od = f" Δ={s['delta_ev']:+.4f} {s['delta_ci95']}" if "delta_ev" in s else ""
            print(
                f"  {opp:12s} n={s['n']:3d} EV={s['mean_ev']:.4f}{od} | "
                f"bluff={s['bluff_rate']:.3f} ({s['bluffs']}/{s['bids']}) "
                f"tok={s['mean_tok']:.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
