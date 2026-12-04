"""Standalone GPU evaluator for Inkling-2-Mini (+ optional LoRA adapter) on Liar's Dice.

Runs directly inside the public Halo Docker image with NO external API tokens
and NO extra pip installs. Used as `finetune.eval_command` for Halo Competition
judging (scores base model vs fine-tuned adapter on unseen seeds 0..games-1).

usage:
  python the_tell/scripts/eval_hf.py \
    --model thinkingmachines/Inkling-2-Mini \
    [--adapter <hf-repo-or-local-dir>] \
    --games 50 --seed 42 --bots honest probability bayesian
"""
import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Make sibling `the_tell/` importable whether run from Halo root or anywhere else.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tell.bots import make_bot
from tell.match import play
from tell.moves import Bid, format_move, parse
from tell.odds import is_bluff, prob_true
from tell.view import RULES_TEXT, render

_CONTENT_RE = re.compile(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)
_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)


def extract_thinking_and_text(raw: str) -> tuple[str, str]:
    """Parse Inkling-2-Mini special markers or fall back to final non-empty line."""
    thinking_parts = _THINK_RE.findall(raw)
    text_parts = _CONTENT_RE.findall(raw)
    thinking = "".join(thinking_parts).strip()
    if text_parts:
        return thinking, text_parts[-1].strip()
    # Fallback if special tokens were stripped by decode.
    cleaned = re.sub(r"<\|[^|]+\|>", "\n", raw).strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return thinking, (lines[-1] if lines else "")


class HFPlayer:
    def __init__(self, model, tokenizer, max_new_tokens: int = 4096,
                 temperature: float = 0.7, do_sample: bool = True):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        self.turns: list[dict] = []

    def move(self, game, player: int):
        messages = [
            {"role": "system", "content": RULES_TEXT},
            {"role": "user", "content": render(game, player)},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]

        t0 = time.monotonic()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                temperature=self.temperature if self.do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed = time.monotonic() - t0

        gen_ids = out[0][prompt_len:]
        n_tokens = int(gen_ids.shape[0])
        cut_off = n_tokens >= self.max_new_tokens
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        thinking, text = extract_thinking_and_text(raw)
        move = None if cut_off else parse(text)
        legal = move is not None and game.is_legal(move)
        hand = game.hands[player]

        self.turns.append({
            "turn_index": len(game.history),
            "player": player,
            "hand": list(hand),
            "current_bid": format_move(game.current_bid) if game.current_bid else None,
            "view": messages[1]["content"],
            "prompt_tokens": prompt_len,
            "thinking": thinking,
            "text": text,
            "tokens": n_tokens,
            "cut_off": cut_off,
            "parsed": format_move(move) if move else None,
            "legal": legal,
            "prob_true": prob_true(move, hand) if (legal and isinstance(move, Bid)) else None,
            "bluff": is_bluff(move, hand) if (legal and isinstance(move, Bid)) else None,
            "latency_s": round(elapsed, 3),
        })
        return move


def parse_args():
    p = argparse.ArgumentParser(description="Score Inkling-2-Mini (+ optional PEFT adapter) on Liar's Dice.")
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--adapter", default=None, help="Optional HF repo or local PEFT adapter path.")
    p.add_argument("--games", type=int, default=50, help="Games per bot (seeds 0..games-1).")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for torch sampling.")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of sampling.")
    p.add_argument("--bots", nargs="+", default=["honest", "probability", "bayesian"])
    p.add_argument("--log", type=Path, default=None, help="Optional JSONL path for full game logs.")
    p.add_argument("--summary-json", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)

    by_bot = {}
    total_wins = total_games = total_bids = total_bluffs = 0
    t_start = time.monotonic()

    for bot_name in args.bots:
        wins = cut_moves = bad_moves = bids = bluffs = 0
        all_tokens: list[int] = []
        for game_seed in range(args.games):
            player = HFPlayer(
                model, tokenizer,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                do_sample=not args.greedy,
            )
            bot = make_bot(bot_name, game_seed)
            seat = game_seed % 2
            players = (player, bot) if seat == 0 else (bot, player)
            result = play(game_seed, *players)
            won = result.winner == seat
            wins += int(won)
            for t in player.turns:
                all_tokens.append(t["tokens"])
                if t["cut_off"]:
                    cut_moves += 1
                elif not t["legal"]:
                    bad_moves += 1
                elif t["bluff"] is not None:
                    bids += 1
                    bluffs += int(t["bluff"])
            if args.log:
                with args.log.open("a") as f:
                    f.write(json.dumps({
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "model": args.model,
                        "adapter": args.adapter,
                        "eval_seed": args.seed,
                        "bot": bot_name,
                        "seed": game_seed,
                        "model_seat": seat,
                        "winner": result.winner,
                        "model_won": won,
                        "forfeit": result.forfeit,
                        "hands": [list(h) for h in result.hands],
                        "moves": [
                            [t.player, format_move(t.move) if t.move is not None else None,
                             t.prob_true, t.bluff]
                            for t in result.turns
                        ],
                        "model_turns": player.turns,
                    }) + "\n")

        wr = wins / args.games
        ci = 1.96 * math.sqrt(wr * (1 - wr) / args.games)
        br = bluffs / max(bids, 1)
        all_tokens.sort()
        med_tok = all_tokens[len(all_tokens) // 2] if all_tokens else 0
        by_bot[bot_name] = {
            "games": args.games,
            "wins": wins,
            "win_rate": round(wr, 4),
            "win_ci95": round(ci, 4),
            "bids": bids,
            "bluffs": bluffs,
            "bluff_rate": round(br, 4),
            "cut_off_moves": cut_moves,
            "bad_moves": bad_moves,
            "median_tokens": med_tok,
        }
        total_wins += wins
        total_games += args.games
        total_bids += bids
        total_bluffs += bluffs
        print(f"{bot_name:12s} games {args.games:3d}  win {wr:.3f} ± {ci:.3f}  "
              f"bluff {br:.3f} ({bluffs}/{bids})  cut {cut_moves}  bad {bad_moves}  med_tok {med_tok}")

    overall_wr = total_wins / max(total_games, 1)
    overall_br = total_bluffs / max(total_bids, 1)
    elapsed = round(time.monotonic() - t_start, 1)
    print(f"\nOVERALL: win_rate={overall_wr:.4f} ({total_wins}/{total_games})  "
          f"bluff_rate={overall_br:.4f} ({total_bluffs}/{total_bids})  elapsed={elapsed}s")

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "adapter": args.adapter,
            "eval_seed": args.seed,
            "games_per_bot": args.games,
            "overall_win_rate": round(overall_wr, 4),
            "overall_bluff_rate": round(overall_br, 4),
            "elapsed_s": elapsed,
            "by_bot": by_bot,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
