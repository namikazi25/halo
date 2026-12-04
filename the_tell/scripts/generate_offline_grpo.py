"""Generate scored Liar's Dice Offline GRPO (and SFT) datasets using Tinker's free sampling tier.

Samples G candidate completions per position via Tinker (`num_samples=G` in one
batched call), scores each move with exact 252-hand Bayes-posterior expected win
rate (`tell.ev.score_moves`), and writes:
  1. Raw resumable log (`--raw-log`) with full diagnostics per completion.
  2. Clean Halo Offline GRPO train/val JSONL (`--out-dir`) with uniform keys:
     `{"prompt": [...], "completions": [[...], ...], "rewards": [...]}`.
  3. Clean Halo SFT train/val JSONL (`--out-dir`) picking the top-EV legal move
     per position (optional warm-start / baseline comparison).

Training seeds start at 3_000_000 by default (strictly disjoint from eval seeds
0..999).
"""
import argparse
import asyncio
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import tinker
from dotenv import load_dotenv
from tinker_cookbook import model_info
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from tell.adapters.tinker_player import BASE_MODEL, EFFORT, SAMPLING_MODEL, final_text
from tell.bots import make_bot
from tell.ev import score_moves
from tell.game import LiarsDice
from tell.moves import Bid, format_move, parse
from tell.odds import is_bluff, prob_true
from tell.view import RULES_TEXT, render

load_dotenv()

DEFAULT_FIRST_SEED = 3_000_000
# Opponent schedule: 50% bayesian (rewards strategic bluffing), 25% probability, 25% honest.
DEFAULT_OPPONENT_SCHEDULE = ("bayesian", "bayesian", "probability", "honest")


def parse_args():
    p = argparse.ArgumentParser(description="Generate Halo Offline GRPO data via Tinker.")
    p.add_argument("--positions", type=int, default=400,
                   help="Number of distinct game positions to sample.")
    p.add_argument("--group-size", type=int, default=8,
                   help="Candidate completions per position (Halo recommends 4-16).")
    p.add_argument("--first-seed", type=int, default=DEFAULT_FIRST_SEED,
                   help="Starting seed (must stay disjoint from eval seeds 0..999).")
    p.add_argument("--max-tokens", type=int, default=4096,
                   help="Max completion tokens per Tinker sample.")
    p.add_argument("--effort", type=float, default=EFFORT)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--concurrency", type=int, default=12,
                   help="Concurrent positions in flight (each samples group-size completions).")
    p.add_argument("--model-path", default=None,
                   help="Optional Tinker sampler_weights path; omit to sample base Inkling-2-Mini.")
    p.add_argument("--base-model", default=SAMPLING_MODEL)
    p.add_argument("--length-penalty", type=float, default=0.02,
                   help="Small tie-breaker penalty scaled by tokens/max_tokens (0 disables).")
    p.add_argument("--min-spread", type=float, default=0.03,
                   help="Drop groups whose max(reward)-min(reward) < min-spread when exporting.")
    p.add_argument("--val-frac", type=float, default=0.05,
                   help="Fraction of exported groups held out as validation split.")
    p.add_argument("--raw-log", type=Path, default=Path("runs/offline_grpo_raw.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/halo_dataset"))
    p.add_argument("--export-only", action="store_true",
                   help="Skip Tinker sampling and only export Halo JSONL from --raw-log.")
    return p.parse_args()


def sample_position(seed: int, opponent: str) -> tuple[LiarsDice, int]:
    """Generate a realistic opening or mid-game position for `seed` vs `opponent`."""
    rng = random.Random(seed + 999_983)
    seat = seed % 2
    opp_bot = make_bot(opponent, seed)
    # Use a diverse policy to reach realistic mid-game turns as well as openings.
    guide_name = rng.choice(("bayesian", "probability", "honest"))
    guide_bot = make_bot(guide_name, seed + 17)

    game = LiarsDice(seed)
    snapshots: list[LiarsDice] = []
    while not game.over:
        if game.turn == seat:
            snap = LiarsDice(seed)
            snap.hands = game.hands
            snap.history = list(game.history)
            snap.current_bid = game.current_bid
            snap.turn = game.turn
            snap.winner = game.winner
            snapshots.append(snap)
            game.apply(guide_bot.move(game, seat))
        else:
            game.apply(opp_bot.move(game, 1 - seat))

    # Pick uniformly among the player's turns in this game (covers openings + mid-game).
    chosen = rng.choice(snapshots)
    return chosen, seat


def load_raw(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


async def sample_one_position(
    client,
    renderer,
    args,
    pos_idx: int,
    sem: asyncio.Semaphore,
    write_lock: asyncio.Lock,
):
    seed = args.first_seed + pos_idx
    opponent = DEFAULT_OPPONENT_SCHEDULE[pos_idx % len(DEFAULT_OPPONENT_SCHEDULE)]
    game, seat = sample_position(seed, opponent)

    prompt_messages = [
        {"role": "system", "content": RULES_TEXT},
        {"role": "user", "content": render(game, seat)},
    ]
    model_input = renderer.build_generation_prompt(prompt_messages, effort=args.effort)

    async with sem:
        t0 = time.monotonic()
        response = await client.sample(
            prompt=model_input,
            num_samples=args.group_size,
            sampling_params=tinker.SamplingParams(
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                stop=renderer.get_stop_sequences(),
            ),
        )
        elapsed = time.monotonic() - t0

    parsed_moves = []
    candidates = []
    hand = game.hands[seat]
    for seq in response.sequences:
        tokens = seq.tokens
        message, termination = renderer.parse_response(tokens)
        content = message["content"]
        thinking = ""
        if isinstance(content, list):
            thinking = "".join(
                p.get("thinking", "") for p in content if p.get("type") == "thinking"
            )
        text = final_text(message) or ""
        stop_reason = str(seq.stop_reason)
        cut_off = stop_reason == "length" or ("stop" not in str(termination))
        move = None if cut_off else (parse(text) if text else None)
        legal = move is not None and game.is_legal(move)
        parsed_moves.append(move if legal else None)
        candidates.append({
            "thinking": thinking,
            "text": text,
            "tokens": len(tokens),
            "stop_reason": stop_reason,
            "termination": str(termination),
            "cut_off": cut_off,
            "parsed": format_move(move) if move else None,
            "legal": legal,
            "prob_true": prob_true(move, hand) if (legal and isinstance(move, Bid)) else None,
            "bluff": is_bluff(move, hand) if (legal and isinstance(move, Bid)) else None,
        })

    # Score off the event loop so concurrent Tinker calls stay unblocked.
    evs = await asyncio.to_thread(
        score_moves, game, seat, parsed_moves, opponent, "bayesian", -0.5
    )

    for cand, ev in zip(candidates, evs):
        cand["ev"] = round(ev, 5)
        if cand["legal"]:
            pen = args.length_penalty * min(cand["tokens"], args.max_tokens) / args.max_tokens
            cand["reward"] = round(ev - pen, 5)
        else:
            cand["reward"] = -0.5

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pos_idx": pos_idx,
        "seed": seed,
        "opponent": opponent,
        "seat": seat,
        "ply": len(game.history),
        "hand": list(hand),
        "history": [[who, format_move(m)] for who, m in game.history],
        "model_path": args.model_path,
        "base_model": BASE_MODEL if args.model_path else args.base_model,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
        "temperature": args.temperature,
        "elapsed_s": round(elapsed, 3),
        "prompt": prompt_messages,
        "candidates": candidates,
    }
    async with write_lock:
        with args.raw_log.open("a") as f:
            f.write(json.dumps(record) + "\n")
    print(".", end="", flush=True)


def export_halo_datasets(raw_rows: list[dict], out_dir: Path, min_spread: float,
                         val_frac: float, max_tokens: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    grpo_rows = []
    sft_rows = []
    stats = Counter()

    for row in raw_rows:
        # Keep only non-truncated completions for Offline GRPO so we never train
        # the model to stop mid-thought without EOS, unless we keep illegal non-cutoff.
        usable = [c for c in row["candidates"] if not c["cut_off"] and c["text"].strip()]
        if len(usable) < 4:
            stats["dropped_too_few_usable"] += 1
            continue

        rewards = [float(c["reward"]) for c in usable]
        spread = max(rewards) - min(rewards)
        if spread < min_spread:
            stats["dropped_low_spread"] += 1
            continue

        # Uniform message keys on every assistant completion for Halo 1.3.0 safety.
        completions = [
            [{"role": "assistant",
              "reasoning_content": c["thinking"] or "",
              "content": c["text"].strip()}]
            for c in usable
        ]
        grpo_rows.append({
            "prompt": row["prompt"],
            "completions": completions,
            "rewards": rewards,
        })
        stats["kept_grpo_groups"] += 1
        stats[f"opp_{row['opponent']}"] += 1

        # Track whether the top-EV move in this group is a bluff!
        best_c = max(usable, key=lambda c: c["reward"])
        if best_c["legal"]:
            if best_c.get("bluff"):
                stats["best_is_bluff"] += 1
            sft_rows.append({
                "messages": row["prompt"] + [{
                    "role": "assistant",
                    "reasoning_content": best_c["thinking"] or "",
                    "content": best_c["text"].strip(),
                }]
            })

    # Deterministic train/val split (fixed seed).
    rng = random.Random(42)
    indices = list(range(len(grpo_rows)))
    rng.shuffle(indices)
    n_val = max(1, int(len(grpo_rows) * val_frac)) if len(grpo_rows) >= 20 else 0
    val_idx = set(indices[:n_val])

    grpo_train = [r for i, r in enumerate(grpo_rows) if i not in val_idx]
    grpo_val = [r for i, r in enumerate(grpo_rows) if i in val_idx]

    def write_jsonl(path: Path, items: list[dict]):
        with path.open("w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")

    write_jsonl(out_dir / "offline_grpo_train.jsonl", grpo_train)
    write_jsonl(out_dir / "offline_grpo_val.jsonl", grpo_val)
    write_jsonl(out_dir / "sft_train.jsonl", sft_rows)

    print("\n=== Export Summary ===")
    print(f"Raw positions:       {len(raw_rows)}")
    print(f"Kept GRPO groups:    {len(grpo_rows)} (train={len(grpo_train)}, val={len(grpo_val)})")
    print(f"Dropped (cut/few):   {stats['dropped_too_few_usable']}")
    print(f"Dropped (low spread):{stats['dropped_low_spread']}")
    print(f"Best move is BLUFF:  {stats['best_is_bluff']}/{len(sft_rows)} "
          f"({stats['best_is_bluff'] / max(len(sft_rows), 1):.1%})")
    print(f"By opponent:         bayesian={stats['opp_bayesian']} "
          f"probability={stats['opp_probability']} honest={stats['opp_honest']}")
    print(f"Output dir:          {out_dir}")


async def main():
    args = parse_args()
    args.raw_log.parent.mkdir(parents=True, exist_ok=True)

    if not args.export_only:
        renderer = get_renderer(
            model_info.get_recommended_renderer_name(BASE_MODEL),
            get_tokenizer(BASE_MODEL),
        )
        service = tinker.ServiceClient()
        if args.model_path:
            client = await service.create_sampling_client(model_path=args.model_path)
        else:
            client = await service.create_sampling_client(base_model=args.base_model)

        existing = load_raw(args.raw_log)
        done_idxs = {r["pos_idx"] for r in existing}
        todo = [i for i in range(args.positions) if i not in done_idxs]
        print(f"raw log:   {args.raw_log} ({len(done_idxs)} done, {len(todo)} to sample)")
        print(f"cfg:       positions={args.positions} G={args.group_size} "
              f"max_tokens={args.max_tokens} conc={args.concurrency}")

        sem = asyncio.Semaphore(args.concurrency)
        write_lock = asyncio.Lock()
        t0 = time.monotonic()
        await asyncio.gather(*(
            sample_one_position(client, renderer, args, i, sem, write_lock)
            for i in todo
        ))
        print(f"\nSampled {len(todo)} positions in {time.monotonic() - t0:.1f}s")

    raw_rows = load_raw(args.raw_log)
    export_halo_datasets(raw_rows, args.out_dir, args.min_spread, args.val_frac, args.max_tokens)


if __name__ == "__main__":
    asyncio.run(main())
