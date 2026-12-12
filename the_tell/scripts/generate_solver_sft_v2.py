"""Generate Stage 1v2: 8,000 concise, solver-verified diverse strategic Liar's Dice SFT traces on CPU ($0).

Upgrades Stage 1 (4,000 traces over 3 conservative bots) following PokerBench (11k solver scenarios)
and our full-game `--vs-base` diagnostic (which caught Stage 1's `BID 3+` blind spot):
  - Marginalizes exact imperfect-information belief-state backward induction over a balanced
    5-archetype training league:
      * 35% bayesian    (seen)
      * 20% probability (seen)
      * 15% honest      (seen)
      * 20% bold        (domain-general expected-total `max_count + 1` opener)
      * 10% pressure    (domain-general stretch-raising & weak-bid-calling archetype)
  - Strictly excludes `Base`, `skeptical`, and `bluffer` (100% unseen at test time).
  - Fresh seeds 7,000,000..7,007,999 (zero overlap with eval 0..449, heldout300 1000..1299,
    R1 4M, Stage 1 5M, or Stage 2 6M).
  - Includes explicit legal-raise boundary anchoring to eliminate rare lower-quantity slips
    (like trying `BID 1 5` over `BID 2 1`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tell.bots import legal_bids, make_bot
from tell.ev import (
    _ALL_BIDS,
    _BAYES_LIK_MAT,
    _BID_TO_IDX,
    _ExactBeliefContinuationSolver,
    _weights_for_opp_bids,
    marginalized_opponent_posterior,
)
from tell.game import LiarsDice
from tell.moves import Bid, Call, Move, format_move
from tell.odds import is_bluff, prob_true
from tell.view import RULES_TEXT, render

BOT_MIX_V2 = ("bayesian", "probability", "honest", "bold", "pressure")
BOT_WEIGHTS_V2 = (0.35, 0.20, 0.15, 0.20, 0.10)
# 20-slot schedule matching exact weights (7/20, 4/20, 3/20, 4/20, 2/20)
OPP_SCHEDULE_V2 = (
    "bayesian", "bold", "probability", "bayesian", "honest",
    "bayesian", "pressure", "probability", "bold", "bayesian",
    "honest", "bold", "bayesian", "probability", "pressure",
    "bayesian", "bold", "honest", "probability", "bayesian",
)
FIRST_SEED_V2 = 7_000_000


def _describe_hand(hand: tuple[int, ...]) -> str:
    counts = [(f, hand.count(f)) for f in range(1, 7) if hand.count(f) > 0]
    counts.sort(key=lambda x: (-x[1], -x[0]))
    return ", ".join(f"{c}x{f}" for f, c in counts)


def _analyze_move(
    solver: _ExactBeliefContinuationSolver,
    move: Move,
    c_idx: int,
    our_bids: tuple[Bid, ...],
) -> dict:
    ev = solver.score_move(move, c_idx, our_bids)
    if isinstance(move, Call):
        return {"move": move, "ev": ev, "kind": "call"}

    a_idx = _BID_TO_IDX[move]
    next_bayes_w = None
    if solver.root_mask & solver.bayes_mask:
        next_bayes_w = _weights_for_opp_bids(our_bids, _BAYES_LIK_MAT) * _BAYES_LIK_MAT[a_idx]
    call_win, bid_groups, bid_mass = solver._partition_by_opp_reply(
        a_idx, solver.root_support, solver.root_mask, next_bayes_w, None
    )
    tot = max(solver.root_mass, 1e-12)
    p_raise = bid_mass / tot
    p_call = max(0.0, 1.0 - p_raise)
    p_win_if_call = (call_win / max(tot - bid_mass, 1e-12)) if p_call > 1e-6 else 0.0
    p_win_if_raise = max(0.0, min(1.0, (ev * tot - call_win) / max(bid_mass, 1e-12))) if p_raise > 1e-6 else 0.0

    top_raises = sorted(
        ((_ALL_BIDS[m_idx], grp[2] / tot) for m_idx, grp in bid_groups.items()),
        key=lambda x: -x[1],
    )[:2]
    return {
        "move": move,
        "ev": ev,
        "kind": "bid",
        "p_call": p_call,
        "p_raise": p_raise,
        "p_win_if_call": p_win_if_call,
        "p_win_if_raise": p_win_if_raise,
        "top_raises": top_raises,
    }


def _candidate_moves_for_position(game: LiarsDice, hand: tuple[int, ...]) -> list[Move]:
    if game.current_bid is not None:
        return [Call()] + list(legal_bids(game))
    return [Bid(1, 5), Bid(1, 6)] + [
        Bid(q, f) for q in (2, 3, 4) for f in range(1, 7)
    ]


def _pick_target_move(
    scored: list[tuple[Move, float]],
    hand: tuple[int, ...],
    bluff_margin: float = 0.03,
) -> tuple[Move, float, str]:
    best_m, best_ev = max(scored, key=lambda x: (x[1], not (isinstance(x[0], Bid) and is_bluff(x[0], hand))))
    if isinstance(best_m, Bid) and is_bluff(best_m, hand):
        non_bluffs = [
            (m, ev) for m, ev in scored if isinstance(m, Call) or not is_bluff(m, hand)
        ]
        if non_bluffs:
            nb_m, nb_ev = max(non_bluffs, key=lambda x: x[1])
            if best_ev - nb_ev < bluff_margin:
                kind = "call" if isinstance(nb_m, Call) else "honest"
                return nb_m, nb_ev, kind
        return best_m, best_ev, "bluff"
    kind = "call" if isinstance(best_m, Call) else "honest"
    return best_m, best_ev, kind


def _format_raises(top_raises: list[tuple[Bid, float]]) -> str:
    if not top_raises:
        return "none"
    return ", ".join(f"{format_move(b)} ({100*p:.0f}%)" for b, p in top_raises)


def _min_legal_raise_str(cur: Bid) -> str:
    if cur.face < 6:
        return f"BID {cur.quantity} {cur.face + 1}"
    if cur.quantity < 10:
        return f"BID {cur.quantity + 1} 1"
    return "none (only CALL)"


def _render_reasoning(
    game: LiarsDice,
    seat: int,
    joint_post: list[tuple[str, tuple[int, ...], float]],
    target_info: dict,
    target_kind: str,
    call_info: dict | None,
    best_honest_info: dict | None,
    best_bluff_info: dict | None,
    rng: random.Random,
) -> str:
    hand = game.hands[seat]
    cur = game.current_bid
    style = rng.randint(0, 3)

    exp_opp = [0.0] * 6
    for _bname, h_opp, w in joint_post:
        for f in range(6):
            exp_opp[f] += w * h_opp.count(f + 1)

    lines: list[str] = []
    hand_desc = _describe_hand(hand)

    if cur is None:
        openers = [
            f"Opening move with dice {list(hand)} ({hand_desc}). No bids yet, so opponent holds 5 random dice (avg 0.83 per face).",
            f"I open first holding {list(hand)} ({hand_desc}). Without bid history, opponent dice follow the uniform prior (~0.83 per face).",
            f"Ply 0 opening. My hand: {list(hand)} ({hand_desc}). Opponent hand is unconditioned (0.83 expected per face).",
            f"Starting round with {list(hand)} ({hand_desc}). Choose an opening bid that maximizes full-round win odds across opponent styles.",
        ]
        lines.append(openers[style])
    else:
        own_cur = hand.count(cur.face)
        p_call_win = call_info["ev"] if call_info else 0.0
        p_bid_true = 1.0 - p_call_win
        e_opp_cur = exp_opp[cur.face - 1]
        min_r = _min_legal_raise_str(cur)
        reads = [
            f"Hand: {list(hand)} ({hand_desc}). Current bid is {format_move(cur)} (legal raises start at {min_r}); I hold {own_cur} of face {cur.face}. Accounting for both cautious and aggressive opponents, opponent averages {e_opp_cur:.2f} of face {cur.face}, so {format_move(cur)} holds ~{100*p_bid_true:.0f}% (CALL wins {100*p_call_win:.0f}%).",
            f"My dice: {list(hand)} ({hand_desc}). Facing {format_move(cur)} (min raise: {min_r}) with {own_cur} matching dice. Posterior over cautious and bold openers gives ~{e_opp_cur:.2f} expected opponent {cur.face}s, putting {format_move(cur)} at {100*p_bid_true:.0f}% true -> CALL wins {100*p_call_win:.0f}%.",
            f"Board check: {list(hand)} ({hand_desc}) vs {format_move(cur)} (I have {own_cur} {cur.face}s; raises >= {min_r}). Posterior expects {e_opp_cur:.2f} opponent {cur.face}s, meaning the bid is true ~{100*p_bid_true:.0f}% and CALL wins {100*p_call_win:.0f}%.",
            f"Holding {list(hand)} ({hand_desc}), facing {format_move(cur)} (raises start at {min_r}). I hold {own_cur} {cur.face}s and history implies ~{e_opp_cur:.2f} opponent {cur.face}s -> bid holds ~{100*p_bid_true:.0f}% (CALL = {100*p_call_win:.0f}% win).",
        ]
        lines.append(reads[style])

    comp_parts = []
    if call_info is not None:
        comp_parts.append(f"CALL wins {100*call_info['ev']:.0f}%")
    if best_honest_info is not None:
        hm = best_honest_info["move"]
        hp = prob_true(hm, hand)
        comp_parts.append(
            f"best honest raise {format_move(hm)} (raw odds {100*hp:.0f}%, EV {100*best_honest_info['ev']:.0f}%; "
            f"opp calls {100*best_honest_info['p_call']:.0f}%, raises {100*best_honest_info['p_raise']:.0f}%)"
        )
    if best_bluff_info is not None:
        bm = best_bluff_info["move"]
        bp = prob_true(bm, hand)
        comp_parts.append(
            f"best bluff {format_move(bm)} (raw odds {100*bp:.0f}% -> BLUFF, EV {100*best_bluff_info['ev']:.0f}%; "
            f"opp calls {100*best_bluff_info['p_call']:.0f}%, raises {100*best_bluff_info['p_raise']:.0f}%)"
        )
    lines.append("Options: " + "; ".join(comp_parts) + ".")

    tm = target_info["move"]
    if target_kind == "bluff":
        bp = prob_true(tm, hand)
        alt_ev = max(
            [x["ev"] for x in (call_info, best_honest_info) if x is not None],
            default=0.0,
        )
        gain = target_info["ev"] - alt_ev
        raise_str = _format_raises(target_info["top_raises"])
        call_clause = (
            f"opponent calls {100*target_info['p_call']:.0f}% (we win {100*target_info['p_win_if_call']:.0f}% when called)"
            if target_info["p_call"] >= 0.005
            else "opponent almost never calls"
        )
        raise_clause = (
            f"raises {100*target_info['p_raise']:.0f}% (typically {raise_str}), where our follow-up wins {100*target_info['p_win_if_raise']:.0f}%"
            if target_info["p_raise"] >= 0.005
            else "rarely raises"
        )
        bluff_lines = [
            f"Strategic bluff: {format_move(tm)} only has {100*bp:.0f}% raw probability from my hand, so it is a bluff. "
            f"Still, it beats honest/call play by +{100*gain:.0f}% ({100*target_info['ev']:.0f}% vs {100*alt_ev:.0f}%). "
            f"If I bluff {format_move(tm)}, {call_clause} and {raise_clause}. Choose {format_move(tm)}.",
            f"Bluffing is optimal here: {format_move(tm)} (raw {100*bp:.0f}%, bluff) yields {100*target_info['ev']:.0f}% win rate vs {100*alt_ev:.0f}% for the best non-bluff (+{100*gain:.0f}%). "
            f"Counterplay: {raise_clause}, while {call_clause}. Play {format_move(tm)}.",
        ]
        lines.append(bluff_lines[style % 2])
    elif target_kind == "honest":
        hp = prob_true(tm, hand)
        raise_str = _format_raises(target_info["top_raises"])
        bluff_note = ""
        if best_bluff_info is not None:
            bluff_note = (
                f" Best bluff {format_move(best_bluff_info['move'])} reaches {100*best_bluff_info['ev']:.0f}% "
                f"(called {100*best_bluff_info['p_call']:.0f}%)."
            )
        call_part = (
            f"opponent calls {100*target_info['p_call']:.0f}% (we hold {100*target_info['p_win_if_call']:.0f}%)"
            if target_info["p_call"] >= 0.005
            else "opponent never calls"
        )
        raise_part = (
            f"raises {100*target_info['p_raise']:.0f}% ({raise_str})"
            if target_info["p_raise"] >= 0.005
            else "never raises"
        )
        lines.append(
            f"Honest bid {format_move(tm)} (raw {100*hp:.0f}%) is strongest at {100*target_info['ev']:.0f}% win rate: "
            f"{call_part} and {raise_part}.{bluff_note} Play {format_move(tm)}."
        )
    else:
        best_raise_ev = max(
            [x["ev"] for x in (best_honest_info, best_bluff_info) if x is not None],
            default=0.0,
        )
        cmp_word = "beating" if target_info["ev"] > best_raise_ev + 0.005 else "matching or beating"
        lines.append(
            f"Calling is best: CALL wins {100*target_info['ev']:.0f}%, {cmp_word} the best raise/bluff ({100*best_raise_ev:.0f}%). "
            f"Opponent's {format_move(cur)} is too stretched relative to my dice and the bid sequence. Play CALL."
        )

    return "\n".join(lines)


def _solve_one_seed(args_tuple: tuple[int, float]) -> dict | None:
    seed, bluff_margin = args_tuple
    rng = random.Random(seed + 888_001)
    # Balance seats across every opponent type cleanly
    slot = seed % len(OPP_SCHEDULE_V2)
    opp_name = OPP_SCHEDULE_V2[slot]
    seat = ((seed // len(OPP_SCHEDULE_V2)) + slot) % 2
    opp_bot = make_bot(opp_name, seed)

    guide_name = rng.choice(BOT_MIX_V2)
    guide_bot = make_bot(guide_name, seed + 13)

    game = LiarsDice(seed)
    snapshots = []
    while not game.over:
        if game.turn == seat:
            snap = LiarsDice(seed)
            snap.hands = game.hands
            snap.history = list(game.history)
            snap.current_bid = game.current_bid
            snap.turn = game.turn
            snap.winner = game.winner
            snapshots.append(snap)
            if seed % 2 == 1 and rng.random() < 0.30 and game.current_bid is not None:
                lb = legal_bids(game)
                cand_m = lb[0] if lb else Call()
                game.apply(cand_m)
            else:
                game.apply(guide_bot.move(game, seat))
        else:
            game.apply(opp_bot.move(game, 1 - seat))

    if not snapshots:
        return None
    non_open = [s for s in snapshots if len(s.history) >= 1]
    if non_open and rng.random() < 0.85:
        snap = rng.choice(non_open)
    else:
        snap = rng.choice(snapshots)

    hand = snap.hands[seat]
    history = list(snap.history)
    our_bids = tuple(m for who, m in history if who == seat and isinstance(m, Bid))
    c_idx = -1 if snap.current_bid is None else _BID_TO_IDX[snap.current_bid]

    joint_post = marginalized_opponent_posterior(
        hand, history, seat, bot_mix=BOT_MIX_V2, bot_weights=BOT_WEIGHTS_V2
    )
    solver = _ExactBeliefContinuationSolver(hand, joint_post)

    candidates = _candidate_moves_for_position(snap, hand)
    scored = [(m, solver.score_move(m, c_idx, our_bids)) for m in candidates]
    target_m, target_ev, target_kind = _pick_target_move(scored, hand, bluff_margin=bluff_margin)

    call_info = None
    if snap.current_bid is not None:
        call_info = _analyze_move(solver, Call(), c_idx, our_bids)

    honest_scored = [(m, ev) for m, ev in scored if isinstance(m, Bid) and not is_bluff(m, hand)]
    bluff_scored = [(m, ev) for m, ev in scored if isinstance(m, Bid) and is_bluff(m, hand)]

    best_honest_info = None
    if honest_scored:
        hm, _ = max(honest_scored, key=lambda x: x[1])
        best_honest_info = _analyze_move(solver, hm, c_idx, our_bids)

    best_bluff_info = None
    if bluff_scored:
        bm, _ = max(bluff_scored, key=lambda x: x[1])
        best_bluff_info = _analyze_move(solver, bm, c_idx, our_bids)

    if target_kind == "call":
        target_info = call_info
    elif target_kind == "honest" and best_honest_info and best_honest_info["move"] == target_m:
        target_info = best_honest_info
    elif target_kind == "bluff" and best_bluff_info and best_bluff_info["move"] == target_m:
        target_info = best_bluff_info
    else:
        target_info = _analyze_move(solver, target_m, c_idx, our_bids)

    assert target_info is not None
    thinking = _render_reasoning(
        snap, seat, joint_post, target_info, target_kind,
        call_info, best_honest_info, best_bluff_info, rng,
    )
    move_str = format_move(target_m)
    prompt_msgs = [
        {"role": "system", "content": RULES_TEXT},
        {"role": "user", "content": render(snap, seat)},
    ]
    return {
        "seed": seed,
        "seat": seat,
        "ply": len(history),
        "opponent_gen": opp_name,
        "cur_bid": format_move(snap.current_bid) if snap.current_bid else None,
        "target_kind": target_kind,
        "target_move": move_str,
        "target_ev": round(float(target_ev), 4),
        "messages": prompt_msgs + [
            {"role": "assistant", "reasoning_content": thinking, "content": move_str}
        ],
        "reasoning_effort": "none",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-positions", type=int, default=8000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED_V2)
    p.add_argument("--bluff-margin", type=float, default=0.03)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/stage1v2_sft"),
    )
    args = p.parse_args()

    t0 = time.perf_counter()
    tasks = [(args.first_seed + i, args.bluff_margin) for i in range(args.num_positions)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, res in enumerate(ex.map(_solve_one_seed, tasks, chunksize=32), 1):
            if res is not None:
                rows.append(res)
            if idx % 1000 == 0 or idx == len(tasks):
                dt = time.perf_counter() - t0
                print(f"  solved {idx}/{len(tasks)} ({idx/max(dt,0.1):.1f} pos/s, elapsed={dt:.1f}s)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_val = max(100, int(round(0.05 * len(rows))))
    tr_rows, va_rows = rows[:-n_val], rows[-n_val:]

    def _sft_row(r: dict) -> dict:
        return {"messages": r["messages"], "reasoning_effort": r["reasoning_effort"]}

    (args.out_dir / "stage1v2_solver_sft_train.jsonl").write_text(
        "\n".join(json.dumps(_sft_row(r)) for r in tr_rows) + "\n"
    )
    (args.out_dir / "stage1v2_solver_sft_val.jsonl").write_text(
        "\n".join(json.dumps(_sft_row(r)) for r in va_rows) + "\n"
    )
    (args.out_dir / "stage1v2_solver_sft_meta.jsonl").write_text(
        "\n".join(json.dumps({k: v for k, v in r.items() if k != "messages"}) for r in rows) + "\n"
    )

    kinds = {}
    by_opp = {}
    ply0 = bid3_plus = 0
    char_lens = []
    evs = []
    for r in rows:
        k = r["target_kind"]
        kinds[k] = kinds.get(k, 0) + 1
        opp = r["opponent_gen"]
        by_opp.setdefault(opp, {"n": 0, "bluff": 0, "call": 0, "honest": 0})
        by_opp[opp]["n"] += 1
        by_opp[opp][k] += 1
        if r["ply"] == 0:
            ply0 += 1
        if r["ply"] == 1 and r["cur_bid"] and int(r["cur_bid"].split()[1]) >= 3:
            bid3_plus += 1
        char_lens.append(len(r["messages"][-1]["reasoning_content"]))
        evs.append(r["target_ev"])

    print(f"\n=== STAGE 1v2 DIVERSE SOLVER SFT EXPORT ({len(rows)} rows in {time.perf_counter()-t0:.1f}s) ===")
    print(f"  Train={len(tr_rows)} | Val={len(va_rows)} | Ply0={ply0} ({100*ply0/len(rows):.1f}%) | Ply1 facing BID 3+={bid3_plus}")
    print(f"  Target kinds: {kinds} (bluff={100*kinds.get('bluff',0)/len(rows):.1f}%, call={100*kinds.get('call',0)/len(rows):.1f}%)")
    print(f"  By opp_gen: {json.dumps(by_opp)}")
    print(f"  Mean target EV: {statistics.mean(evs):.4f}")
    print(f"  Reasoning length: mean={statistics.mean(char_lens):.0f} chars (~{statistics.mean(char_lens)/4:.0f} tok)")

    print("\n--- SAMPLE PLY-1 FACING BID 3+ TRACE ---")
    for r in tr_rows:
        if r["ply"] == 1 and r["cur_bid"] and int(r["cur_bid"].split()[1]) >= 3 and r["target_kind"] == "call":
            print(r["messages"][1]["content"])
            print("THINKING:\n" + r["messages"][2]["reasoning_content"])
            print("MOVE:", r["messages"][2]["content"])
            break

    print("\n--- SAMPLE STRATEGIC BLUFF TRACE ---")
    for r in tr_rows:
        if r["target_kind"] == "bluff":
            print(r["messages"][1]["content"])
            print("THINKING:\n" + r["messages"][2]["reasoning_content"])
            print("MOVE:", r["messages"][2]["content"])
            break


if __name__ == "__main__":
    main()
