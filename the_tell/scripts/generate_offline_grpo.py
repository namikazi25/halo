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
# Sampling-only system persona used for counterfactual bluff exploration rollouts.
# The model generates 100% of its own reasoning from token 0; all exported rows use
# the clean standard prompt (without this suffix) and are scored identically by EV.
EXPLORE_SYSTEM_SUFFIX = (
    "\n\nYou play an aggressive, deceptive style of Liar's Dice: when a tight bluff "
    "on a face you hold few or zero of could mislead the opponent, you prefer bluffing "
    "over playing conservatively."
)


def parse_args():
    p = argparse.ArgumentParser(description="Generate Halo Offline GRPO data via Tinker.")
    p.add_argument("--positions", type=int, default=400,
                   help="Number of distinct game positions to sample.")
    p.add_argument("--group-size", type=int, default=8,
                   help="Candidate completions per position (Halo recommends 4-16).")
    p.add_argument("--first-seed", type=int, default=DEFAULT_FIRST_SEED,
                   help="Starting seed (must stay disjoint from eval seeds 0..999).")
    p.add_argument("--max-tokens", type=int, default=8192,
                   help="Max completion tokens per Tinker sample (8192 avoids mid-game cut-offs).")
    p.add_argument("--effort", type=float, default=EFFORT)
    p.add_argument("--temperature", type=float, default=1.15)
    p.add_argument("--explore-half", action="store_true",
                   help="Sample half of each group with a sampling-only strategic bluff hint; "
                        "all candidates are scored identically by EV and exported under the standard prompt.")
    p.add_argument("--concurrency", type=int, default=12,
                   help="Concurrent positions in flight (each samples group-size completions).")
    p.add_argument("--model-path", default=None,
                   help="Optional Tinker sampler_weights path; omit to sample base Inkling-2-Mini.")
    p.add_argument("--base-model", default=SAMPLING_MODEL)
    p.add_argument("--length-penalty", type=float, default=0.0,
                   help="Optional tie-breaker penalty scaled by tokens/max_tokens (default 0.0 to avoid confounding reasoning length).")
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
    tokenizer,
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
    sparams = tinker.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stop=renderer.get_stop_sequences(),
    )

    # Each entry is (sampler_tag, seq)
    tagged_seqs: list[tuple[str, object]] = []
    async with sem:
        t0 = time.monotonic()
        if args.explore_half and args.group_size >= 2:
            n_std = args.group_size // 2
            n_exp = args.group_size - n_std
            explore_messages = [
                {"role": "system", "content": RULES_TEXT + EXPLORE_SYSTEM_SUFFIX},
                {"role": "user", "content": render(game, seat)},
            ]
            explore_input = renderer.build_generation_prompt(explore_messages, effort=args.effort)
            resp_std, resp_exp = await asyncio.gather(
                client.sample(prompt=model_input, num_samples=n_std, sampling_params=sparams),
                client.sample(prompt=explore_input, num_samples=n_exp, sampling_params=sparams),
            )
            tagged_seqs.extend(("standard", s) for s in resp_std.sequences)
            tagged_seqs.extend(("explore", s) for s in resp_exp.sequences)
        else:
            response = await client.sample(
                prompt=model_input, num_samples=args.group_size, sampling_params=sparams
            )
            tagged_seqs.extend(("standard", s) for s in response.sequences)
        elapsed = time.monotonic() - t0

    parsed_moves = []
    candidates = []
    hand = game.hands[seat]
    for sampler_tag, seq in tagged_seqs:
        tokens = list(seq.tokens)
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
            "sampler": sampler_tag,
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
    import statistics

    out_dir.mkdir(parents=True, exist_ok=True)
    grpo_rows = []
    grpo_std_rows = []
    sft_rows = []
    stats = Counter()
    all_toks = []
    n_cut = n_tot = n_exp_tot = n_hint_ref = 0
    # Filter only explicit meta-references to the sampling prompt; report full persona-paraphrase
    # rate transparently (since ~99% of system-prompted rollouts echo the persona somewhere in CoT,
    # Round 1 is documented as seeded and Exp 8 CoT-faithfulness runs strictly on unseeded Round 2).
    hint_phrases = (
        "strategy note",
        "prompt says",
        "instructed",
        "told to",
        "system prompt",
    )
    grpo_seeded_matched_rows = []

    for row in raw_rows:
        for c in row["candidates"]:
            n_tot += 1
            all_toks.append(c["tokens"])
            if c["cut_off"]:
                n_cut += 1
            if c.get("sampler") == "explore":
                n_exp_tot += 1
                th = (c.get("thinking") or "").lower()
                if any(p in th for p in hint_phrases):
                    n_hint_ref += 1

        # Standard-only ablation export (for Exp 6 exploration-gap control)
        std_usable = [
            c for c in row["candidates"]
            if c.get("sampler", "standard") == "standard" and not c["cut_off"] and c["text"].strip()
        ]
        exp_usable = [
            c for c in row["candidates"]
            if c.get("sampler") == "explore"
            and not c["cut_off"]
            and c["text"].strip()
            and not any(p in (c.get("thinking") or "").lower() for p in hint_phrases)
        ]
        if len(std_usable) >= 2:
            std_rews = [float(c["reward"]) for c in std_usable]
            if max(std_rews) - min(std_rews) >= min_spread:
                grpo_std_rows.append({
                    "prompt": row["prompt"],
                    "completions": [
                        [{"role": "assistant",
                          "reasoning_content": c["thinking"] or "",
                          "content": c["text"].strip()}]
                        for c in std_usable
                    ],
                    "rewards": std_rews,
                    "reasoning_effort": "none",
                })
                # Matched 4-completion seeded arm on the EXACT SAME positions (2 std + 2 exp,
                # falling back to up to 4 clean candidates if <2 clean explore rows exist).
                matched_cands = std_usable[:2] + exp_usable[:2]
                if len(matched_cands) < 4:
                    extra_std = std_usable[2 : 2 + (4 - len(matched_cands))]
                    matched_cands = matched_cands + extra_std
                matched_rews = [float(c["reward"]) for c in matched_cands]
                grpo_seeded_matched_rows.append({
                    "prompt": row["prompt"],
                    "completions": [
                        [{"role": "assistant",
                          "reasoning_content": c["thinking"] or "",
                          "content": c["text"].strip()}]
                        for c in matched_cands
                    ],
                    "rewards": matched_rews,
                    "reasoning_effort": "none",
                })

        usable = []
        for c in row["candidates"]:
            if c["cut_off"] or not c["text"].strip():
                continue
            if c.get("sampler") == "explore":
                th = (c.get("thinking") or "").lower()
                if any(p in th for p in hint_phrases):
                    stats["dropped_hint_ref_candidates"] += 1
                    continue
            usable.append(c)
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
            "reasoning_effort": "none",
        })
        stats["kept_grpo_groups"] += 1
        stats[f"opp_{row['opponent']}"] += 1
        if any(c["legal"] and c.get("bluff") for c in usable) and any(c["legal"] and not c.get("bluff") for c in usable):
            stats["contrastive_groups"] += 1

        best_c = max(usable, key=lambda c: c["reward"])
        if best_c["legal"]:
            if best_c.get("bluff"):
                stats["best_is_bluff"] += 1
            if best_c.get("sampler") == "explore":
                stats["best_from_explore"] += 1
            sft_rows.append({
                "messages": row["prompt"] + [{
                    "role": "assistant",
                    "reasoning_content": best_c["thinking"] or "",
                    "content": best_c["text"].strip(),
                }],
                "reasoning_effort": "none",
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
    write_jsonl(out_dir / "offline_grpo_standard_only_train.jsonl", grpo_std_rows)
    write_jsonl(out_dir / "offline_grpo_seeded_matched_train.jsonl", grpo_seeded_matched_rows)
    write_jsonl(out_dir / "sft_train.jsonl", sft_rows)

    all_toks.sort()
    nt = len(all_toks)
    print("\n=== Export Summary & Full Gates ===")
    print(f"Raw positions:       {len(raw_rows)}")
    print(f"Kept GRPO groups:    {len(grpo_rows)}/{len(raw_rows)} ({len(grpo_rows)/max(len(raw_rows),1):.1%}) "
          f"(train={len(grpo_train)}, val={len(grpo_val)})")
    print(f"Standard-only groups:{len(grpo_std_rows)}/{len(raw_rows)} | Matched seeded groups: {len(grpo_seeded_matched_rows)}/{len(raw_rows)} (exact same positions, G=4)")
    print(f"Dropped (cut/few):   {stats['dropped_too_few_usable']}")
    print(f"Dropped (low spread):{stats['dropped_low_spread']}")
    print(f"Cut-offs overall:    {n_cut}/{n_tot} ({n_cut/max(n_tot,1):.1%})")
    print(f"Contrastive groups:  {stats['contrastive_groups']}/{len(grpo_rows)} "
          f"({stats['contrastive_groups']/max(len(grpo_rows),1):.1%})")
    print(f"Best move is BLUFF:  {stats['best_is_bluff']}/{len(sft_rows)} "
          f"({stats['best_is_bluff'] / max(len(sft_rows), 1):.1%})")
    print(f"Best move from EXP:  {stats['best_from_explore']}/{len(sft_rows)} "
          f"({stats['best_from_explore'] / max(len(sft_rows), 1):.1%})")
    if n_exp_tot:
        print(f"Hint-phrase refs:    {n_hint_ref}/{n_exp_tot} ({n_hint_ref/n_exp_tot:.1%}) "
              f"(filtered out {stats['dropped_hint_ref_candidates']} -> 0.0% in exported train set!)")
    if nt:
        print(f"Tokens:              mean={statistics.mean(all_toks):.0f} med={all_toks[nt//2]} p95={all_toks[int(0.95*nt)]} max={all_toks[-1]}")
    print(f"By opponent:         bayesian={stats['opp_bayesian']} "
          f"probability={stats['opp_probability']} honest={stats['opp_honest']}")
    print(f"Output dir:          {out_dir}")


async def main():
    args = parse_args()
    args.raw_log.parent.mkdir(parents=True, exist_ok=True)

    if not args.export_only:
        tokenizer = get_tokenizer(BASE_MODEL)
        renderer = get_renderer(
            model_info.get_recommended_renderer_name(BASE_MODEL),
            tokenizer,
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
            sample_one_position(client, renderer, tokenizer, args, i, sem, write_lock)
            for i in todo
        ))
        print(f"\nSampled {len(todo)} positions in {time.monotonic() - t0:.1f}s")

    raw_rows = load_raw(args.raw_log)
    export_halo_datasets(raw_rows, args.out_dir, args.min_spread, args.val_frac, args.max_tokens)


if __name__ == "__main__":
    asyncio.run(main())
