"""Low-variance expected win-rate evaluation of moves using exact 252-hand Bayes posteriors.

Uses ONLY information observable to `player` (own hand + public bid history +
opponent policy/prior). Never peeks at the opponent's actual hidden dice or
hidden bot identity.

Exact Continuation Assumptions
------------------------------
The exact belief-state continuation solver (`score_moves_marginalized_exact` and
`score_moves_marginalized(..., continuation="exact")`) is **exact ONLY under the
following documented assumptions** (verified against `tell.game`, `tell.odds`,
and `tell.bots`):

1. **Game rules (`tell.game.LiarsDice`)**: Single-round 2-player Liar's Dice with
   `DICE_PER_PLAYER = 5` dice per player (`TOTAL_DICE = 10`), faces `1..6`, no wilds,
   strictly increasing bids up to `Bid(10, 6)`, and zero-sum terminal payoff
   (`1.0` for `winner == player`, `0.0` for `winner == 1 - player`).
2. **Hand prior (`tell.odds.HAND_PRIORS`)**: The opponent's 5 dice are drawn i.i.d.
   uniformly from `{1..6}` (independent of `own_hand` and opponent identity),
   giving exact multinomial probabilities over all 252 sorted 5-die hands.
3. **Deterministic opponent policy mix (`tell.bots`)**: The opponent is drawn from
   `bot_mix` with prior probabilities proportional to `bot_weights`, where every
   bot in `bot_mix` is strictly deterministic and stateless across calls
   (`DETERMINISTIC_BOTS = {"honest", "probability", "bayesian", "skeptical", "bold", "pressure"}`).
   Stochastic bots (`"random"`, `"bluffer"`) are rejected with `ValueError`.
4. **Zero-mass history fallback**: If a supplied public history is impossible under
   every `(bot, h_opp)` in `bot_mix x HAND_PRIORS`, `marginalized_opponent_posterior`
   falls back to the unconditioned prior `(bot_weights / sum(bot_weights)) x HAND_PRIORS`.
   Continuation values are exact with respect to the resulting belief state.
5. **Imperfect-information optimality (no peeking)**: After each candidate move,
   the joint posterior over `(bot, h_opp)` is conditioned via exact Bayes' rule on
   each observable opponent reply `m_opp`, and on our next turn the solver selects
   ONE single legal move for the ENTIRE conditioned posterior (never a different
   move per hidden hand or hidden bot).
"""
from functools import lru_cache, reduce
import operator

import numpy as np

from tell.bots import (
    BayesianBot,
    SkepticalBot,
    _bid_probs_for_all_hands,
    make_bot,
)
from tell.game import DICE_PER_PLAYER, LiarsDice, TOTAL_DICE
from tell.moves import Bid, Call, Move
from tell.odds import HAND_PRIORS, prob_true

DETERMINISTIC_BOTS = {"honest", "probability", "bayesian", "skeptical", "bold", "pressure"}
STOCHASTIC_BOTS = {"random", "bluffer"}
_HISTORY_DEPENDENT_BOTS = {"bayesian", "skeptical"}

# Canonical sorted ordering of all 60 legal bids: index 0..59, Call == -1.
_CALL_IDX = -1
_ALL_BIDS: tuple[Bid, ...] = tuple(
    Bid(q, f) for q in range(1, TOTAL_DICE + 1) for f in range(1, 7)
)
_BID_TO_IDX: dict[Bid, int] = {b: i for i, b in enumerate(_ALL_BIDS)}
_BID_Q: tuple[int, ...] = tuple(b.quantity for b in _ALL_BIDS)
_BID_F_IDX: tuple[int, ...] = tuple(b.face - 1 for b in _ALL_BIDS)

# Precomputed 252 canonical hands from HAND_PRIORS.
_HANDS: tuple[tuple[int, ...], ...] = tuple(h for h, _c, _p in HAND_PRIORS)
_HAND_COUNTS: tuple[tuple[int, ...], ...] = tuple(c for _h, c, _p in HAND_PRIORS)
_HAND_TO_IDX: dict[tuple[int, ...], int] = {h: i for i, h in enumerate(_HANDS)}

# Exact prior prob_true(Bid(q, f), hand) depends only on need = q - own_count.
_DUMMY_ZERO_HAND = (1, 1, 1, 1, 1)  # has zero count of face 2
_PROB_TRUE_BY_NEED: dict[int, float] = {
    need: prob_true(Bid(max(1, need), 2), _DUMMY_ZERO_HAND) if need > 0 else 1.0
    for need in range(-DICE_PER_PLAYER, TOTAL_DICE + 1)
}
_PROB_TRUE_BY_NEED.update(
    {need: 0.0 for need in range(DICE_PER_PLAYER + 1, TOTAL_DICE + 1)}
)

# Precomputed numpy arrays for fast incremental BayesianBot / SkepticalBot likelihood updates.
_PRIOR_W: np.ndarray = np.array([p for _h, _c, p in HAND_PRIORS], dtype=np.float64)
_BID_PROBS_MAT: np.ndarray = np.array(
    [_bid_probs_for_all_hands(b) for b in _ALL_BIDS], dtype=np.float64
)
_BAYES_LIK_MAT: np.ndarray = _BID_PROBS_MAT + BayesianBot.BLUFF_EPS
_SKEP_LIK_MAT: np.ndarray = _BID_PROBS_MAT + SkepticalBot.BLUFF_EPS

# Binary indicator matrix (30, 252): row f*5 + (need-1) marks hands with count(f) >= need.
_TAIL_MAT: np.ndarray = np.zeros((30, len(HAND_PRIORS)), dtype=np.float64)
for _h_i, _cnts in enumerate(_HAND_COUNTS):
    for _f_i in range(6):
        _c_val = _cnts[_f_i]
        for _nd in range(1, min(_c_val, DICE_PER_PLAYER) + 1):
            _TAIL_MAT[_f_i * 5 + (_nd - 1), _h_i] = 1.0

# Exact HAND_PRIORS-order getters for bit-identical tie resolution against tell.bots._cached_face_marginals.
_FACE_COUNT_GETTERS = tuple(
    tuple(
        operator.itemgetter(
            *[h for h in range(len(HAND_PRIORS)) if _HAND_COUNTS[h][f] == k]
        )
        for k in range(1, DICE_PER_PLAYER + 1)
    )
    for f in range(6)
)
_ADD = operator.add
# Margin for exact tie-resolution fallback (max observed BLAS-vs-sequential diff is ~4.4e-16).
_TIE_EPS = 1e-11


def _validate_deterministic_mix(
    bot_mix: tuple[str, ...],
    bot_weights: tuple[float, ...],
) -> None:
    if not bot_mix or len(bot_mix) != len(bot_weights):
        raise ValueError("bot_mix and bot_weights must be non-empty and equal length")
    for bname in bot_mix:
        if bname not in DETERMINISTIC_BOTS:
            raise ValueError(
                f"bot {bname!r} is not in DETERMINISTIC_BOTS={sorted(DETERMINISTIC_BOTS)}; "
                "exact belief-state inference requires strictly deterministic opponent policies"
            )
    if any(w < 0.0 for w in bot_weights) or sum(bot_weights) <= 0.0:
        raise ValueError("bot_weights must be non-negative with positive sum")


@lru_cache(maxsize=8)
def _static_bot_table(bot_name: str) -> tuple[tuple[int, ...], ...]:
    """Precomputed move indices table[c_idx + 1][hand_idx] for memoryless bots & openings."""
    rows: list[tuple[int, ...]] = []
    for c_idx in range(-1, len(_ALL_BIDS)):
        row: list[int] = []
        for h_idx in range(len(_HANDS)):
            counts = _HAND_COUNTS[h_idx]
            if bot_name == "honest":
                chosen = _CALL_IDX
                for b_idx in range(c_idx + 1, len(_ALL_BIDS)):
                    need = _BID_Q[b_idx] - counts[_BID_F_IDX[b_idx]]
                    if _PROB_TRUE_BY_NEED[need] >= 0.5:
                        chosen = b_idx
                        break
                row.append(chosen)
            elif bot_name == "probability":
                if c_idx == -1:
                    best_idx = 0
                    best_key = (-1.0, -1)
                    for b_idx in range(len(_ALL_BIDS)):
                        p = _PROB_TRUE_BY_NEED[_BID_Q[b_idx] - counts[_BID_F_IDX[b_idx]]]
                        key = (p, b_idx)
                        if key > best_key:
                            best_key = key
                            best_idx = b_idx
                    row.append(best_idx)
                elif c_idx == len(_ALL_BIDS) - 1:
                    row.append(_CALL_IDX)
                else:
                    best_idx = -1
                    best_key = (-1.0, -999, -999)
                    best_p = -1.0
                    for b_idx in range(c_idx + 1, len(_ALL_BIDS)):
                        q = _BID_Q[b_idx]
                        f_idx = _BID_F_IDX[b_idx]
                        p = _PROB_TRUE_BY_NEED[q - counts[f_idx]]
                        key = (p, -q, -(f_idx + 1))
                        if key > best_key:
                            best_key = key
                            best_idx = b_idx
                            best_p = p
                    p_call_wins = 1.0 - _PROB_TRUE_BY_NEED[
                        _BID_Q[c_idx] - counts[_BID_F_IDX[c_idx]]
                    ]
                    row.append(_CALL_IDX if p_call_wins > best_p else best_idx)
            elif bot_name == "bold":
                if c_idx == -1:
                    max_c = max(counts)
                    face = max(f for f in range(1, 7) if counts[f - 1] == max_c)
                    qty = min(max_c + 1, TOTAL_DICE)
                    row.append((qty - 1) * 6 + (face - 1))
                elif c_idx == len(_ALL_BIDS) - 1:
                    row.append(_CALL_IDX)
                else:
                    best_idx = -1
                    best_key = (-1.0, -999, -999)
                    best_p = -1.0
                    for b_idx in range(c_idx + 1, len(_ALL_BIDS)):
                        q = _BID_Q[b_idx]
                        f_idx = _BID_F_IDX[b_idx]
                        p = _PROB_TRUE_BY_NEED[q - counts[f_idx]]
                        key = (p, -q, -(f_idx + 1))
                        if key > best_key:
                            best_key = key
                            best_idx = b_idx
                            best_p = p
                    p_call_wins = 1.0 - _PROB_TRUE_BY_NEED[
                        _BID_Q[c_idx] - counts[_BID_F_IDX[c_idx]]
                    ]
                    row.append(_CALL_IDX if p_call_wins > best_p else best_idx)
            elif bot_name == "pressure":
                if c_idx == -1:
                    max_c = max(counts)
                    if max_c == 1:
                        row.append((2 - 1) * 6 + (5 - 1))  # BID 2 5
                    else:
                        face = min(f for f in range(1, 7) if counts[f - 1] == max_c)
                        qty = min(max_c + 1, TOTAL_DICE)
                        row.append((qty - 1) * 6 + (face - 1))
                elif c_idx == len(_ALL_BIDS) - 1:
                    row.append(_CALL_IDX)
                else:
                    cur_p = _PROB_TRUE_BY_NEED[
                        _BID_Q[c_idx] - counts[_BID_F_IDX[c_idx]]
                    ]
                    if cur_p < 0.35:
                        row.append(_CALL_IDX)
                    else:
                        best_idx = -1
                        best_key = (-1.0, -999, -999)
                        best_p = -1.0
                        for b_idx in range(c_idx + 1, len(_ALL_BIDS)):
                            q = _BID_Q[b_idx]
                            f_idx = _BID_F_IDX[b_idx]
                            p = _PROB_TRUE_BY_NEED[q - counts[f_idx]]
                            key = (p, -q, -(f_idx + 1))
                            if key > best_key:
                                best_key = key
                                best_idx = b_idx
                                best_p = p
                        p_call_wins = 1.0 - cur_p
                        row.append(_CALL_IDX if p_call_wins > best_p + 0.12 else best_idx)
            else:
                raise ValueError(f"unsupported static bot: {bot_name!r}")
        rows.append(tuple(row))
    return tuple(rows)


def _fast_tails_from_w(w: np.ndarray) -> tuple[tuple[float, ...], ...]:
    """Fast BLAS tail probabilities (accurate to ~4.4e-16 vs bots.py)."""
    inv_t = 1.0 / float(w.sum())
    t30 = ((_TAIL_MAT @ w) * inv_t).tolist()
    return (
        (1.0, t30[0], t30[1], t30[2], t30[3], t30[4], 0.0),
        (1.0, t30[5], t30[6], t30[7], t30[8], t30[9], 0.0),
        (1.0, t30[10], t30[11], t30[12], t30[13], t30[14], 0.0),
        (1.0, t30[15], t30[16], t30[17], t30[18], t30[19], 0.0),
        (1.0, t30[20], t30[21], t30[22], t30[23], t30[24], 0.0),
        (1.0, t30[25], t30[26], t30[27], t30[28], t30[29], 0.0),
    )


def _exact_tails_from_w(w: np.ndarray) -> tuple[tuple[float, ...], ...]:
    """Bit-identical suffix sums matching tell.bots._cached_face_marginals in HAND_PRIORS order."""
    w_list = w.tolist()
    total = sum(w_list)
    inv_total = 1.0 / total if total > 0 else 1.0
    p_list = (w * inv_total).tolist()
    tails = []
    for f in range(6):
        gf = _FACE_COUNT_GETTERS[f]
        m = [
            reduce(_ADD, vals, 0.0) if isinstance(vals, tuple) else vals
            for vals in (gf[k](p_list) for k in range(5))
        ]
        tails.append(
            (1.0, sum(m[0:]), sum(m[1:]), sum(m[2:]), sum(m[3:]), m[4], 0.0)
        )
    return tuple(tails)


def _weights_for_opp_bids(opp_bids: tuple[Bid, ...], lik_mat: np.ndarray) -> np.ndarray:
    w = _PRIOR_W.copy()
    for b in opp_bids:
        w *= lik_mat[_BID_TO_IDX[b]]
    return w


def _bayesian_family_move_exact(
    hand_idx: int,
    c_idx: int,
    tails: tuple[tuple[float, ...], ...],
    call_margin: float,
    prior_call_floor: float | None,
) -> int:
    """Exact move index given bit-exact `tails` (no tie check needed)."""
    if c_idx == -1:
        return _static_bot_table("probability")[0][hand_idx]
    if c_idx == len(_ALL_BIDS) - 1:
        return _CALL_IDX

    counts = _HAND_COUNTS[hand_idx]
    cur_q = _BID_Q[c_idx]
    cur_f_idx = _BID_F_IDX[c_idx]

    best_idx = -1
    best_p = -1.0
    best_neg_q = -999
    best_neg_f = -999
    for f_idx in range(6):
        q = cur_q if f_idx > cur_f_idx else cur_q + 1
        if q > TOTAL_DICE:
            continue
        need = q - counts[f_idx]
        p = 1.0 if need <= 0 else (0.0 if need > DICE_PER_PLAYER else tails[f_idx][need])
        neg_q = -q
        neg_f = -(f_idx + 1)
        if (p > best_p) or (
            p == best_p
            and (neg_q > best_neg_q or (neg_q == best_neg_q and neg_f > best_neg_f))
        ):
            best_p = p
            best_neg_q = neg_q
            best_neg_f = neg_f
            best_idx = (q - 1) * 6 + f_idx

    cur_need = cur_q - counts[cur_f_idx]
    cur_post_p = (
        1.0
        if cur_need <= 0
        else (0.0 if cur_need > DICE_PER_PLAYER else tails[cur_f_idx][cur_need])
    )
    p_call_wins = 1.0 - cur_post_p
    if p_call_wins + call_margin > best_p:
        return _CALL_IDX
    if prior_call_floor is not None and _PROB_TRUE_BY_NEED[cur_need] < prior_call_floor:
        return _CALL_IDX
    return best_idx


def _bayesian_family_move_fast_or_tie(
    hand_idx: int,
    c_idx: int,
    fast_tails: tuple[tuple[float, ...], ...],
    call_margin: float,
    prior_call_floor: float | None,
) -> int:
    """Returns move index (`-1` or `0..59`), or `-2` if a floating-point near-tie needs exact tails."""
    if c_idx == -1:
        return _static_bot_table("probability")[0][hand_idx]
    if c_idx == len(_ALL_BIDS) - 1:
        return _CALL_IDX

    counts = _HAND_COUNTS[hand_idx]
    cur_q = _BID_Q[c_idx]
    cur_f_idx = _BID_F_IDX[c_idx]

    best_idx = -1
    best_p = -1.0
    second_p = -1.0
    best_neg_q = -999
    best_neg_f = -999
    for f_idx in range(6):
        q = cur_q if f_idx > cur_f_idx else cur_q + 1
        if q > TOTAL_DICE:
            continue
        need = q - counts[f_idx]
        p = 1.0 if need <= 0 else (0.0 if need > DICE_PER_PLAYER else fast_tails[f_idx][need])
        neg_q = -q
        neg_f = -(f_idx + 1)
        if p > best_p:
            second_p = best_p
            best_p = p
            best_neg_q = neg_q
            best_neg_f = neg_f
            best_idx = (q - 1) * 6 + f_idx
        elif p == best_p:
            second_p = best_p
            if neg_q > best_neg_q or (neg_q == best_neg_q and neg_f > best_neg_f):
                best_neg_q = neg_q
                best_neg_f = neg_f
                best_idx = (q - 1) * 6 + f_idx
        elif p > second_p:
            second_p = p

    cur_need = cur_q - counts[cur_f_idx]
    if prior_call_floor is not None and _PROB_TRUE_BY_NEED[cur_need] < prior_call_floor:
        return _CALL_IDX

    cur_post_p = (
        1.0
        if cur_need <= 0
        else (0.0 if cur_need > DICE_PER_PLAYER else fast_tails[cur_f_idx][cur_need])
    )
    p_call_wins = 1.0 - cur_post_p
    diff_call = (p_call_wins + call_margin) - best_p
    if abs(diff_call) <= _TIE_EPS:
        return -2
    if diff_call > 0.0:
        return _CALL_IDX
    # Raising beats calling; check if another face was within floating-point tie tolerance.
    if best_p - second_p <= _TIE_EPS:
        return -2
    return best_idx


@lru_cache(maxsize=65536)
def _cached_exact_tails(opp_bids: tuple[Bid, ...], is_skeptical: bool) -> tuple[tuple[float, ...], ...]:
    w = _weights_for_opp_bids(opp_bids, _SKEP_LIK_MAT if is_skeptical else _BAYES_LIK_MAT)
    return _exact_tails_from_w(w)


def _deterministic_bot_move_idx(
    bot_name: str,
    hand_idx: int,
    c_idx: int,
    opp_bids: tuple[Bid, ...],
) -> int:
    """Fast exact move index matching `make_bot(bot_name, 0).move(game, opp)` bit-for-bit."""
    if bot_name in ("honest", "probability", "bold", "pressure"):
        return _static_bot_table(bot_name)[c_idx + 1][hand_idx]
    if bot_name == "bayesian":
        if c_idx == -1:
            return _static_bot_table("probability")[0][hand_idx]
        tails = _cached_exact_tails(opp_bids, False)
        return _bayesian_family_move_exact(hand_idx, c_idx, tails, 0.0, None)
    if bot_name == "skeptical":
        if c_idx == -1:
            return _static_bot_table("probability")[0][hand_idx]
        tails = _cached_exact_tails(opp_bids, True)
        return _bayesian_family_move_exact(
            hand_idx, c_idx, tails, SkepticalBot.CALL_MARGIN, 0.30
        )
    raise ValueError(f"unsupported deterministic bot: {bot_name!r}")


def _clone_with_hands(
    hands: tuple[tuple[int, ...], tuple[int, ...]],
    history: list[tuple[int, Move]],
) -> LiarsDice:
    g = LiarsDice(0)
    g.hands = hands
    g.history = []
    g.current_bid = None
    g.turn = 0
    g.winner = None
    for _who, m in history:
        g.apply(m)
    return g


def consistent_opponent_posterior(
    own_hand: tuple[int, ...],
    history: list[tuple[int, Move]],
    player: int,
    opponent_name: str,
) -> list[tuple[tuple[int, ...], float]]:
    """Exact posterior over the 252 opponent hands consistent with `history`."""
    opp = 1 - player
    opp_moves = [(idx, m) for idx, (who, m) in enumerate(history) if who == opp]
    if opponent_name not in DETERMINISTIC_BOTS or not opp_moves:
        return [(h, prior) for h, _c, prior in HAND_PRIORS]

    opp_checks: list[tuple[int, tuple[Bid, ...], int]] = []
    c_idx = -1
    our_bids: list[Bid] = []
    for who, move in history:
        m_idx = _CALL_IDX if isinstance(move, Call) else _BID_TO_IDX[move]
        if who == opp:
            opp_checks.append((c_idx, tuple(our_bids), m_idx))
        elif isinstance(move, Bid):
            our_bids.append(move)
        if isinstance(move, Bid):
            c_idx = m_idx

    matches: list[tuple[tuple[int, ...], float]] = []
    total = 0.0
    for h_idx, (h_opp, _counts, prior) in enumerate(HAND_PRIORS):
        ok = True
        for chk_c, chk_our_bids, expected in opp_checks:
            if _deterministic_bot_move_idx(opponent_name, h_idx, chk_c, chk_our_bids) != expected:
                ok = False
                break
        if ok:
            matches.append((h_opp, prior))
            total += prior

    if not matches or total <= 0.0:
        return [(h, prior) for h, _c, prior in HAND_PRIORS]
    inv = 1.0 / total
    return [(h, w * inv) for h, w in matches]


def score_moves(
    game: LiarsDice,
    player: int,
    moves: list[Move | None],
    opponent_name: str,
    rollout_bot: str = "bayesian",
    illegal_reward: float = -1.0,
    n_stochastic_seeds: int = 20,
) -> list[float]:
    """Expected win rate in [0, 1] for each candidate move (or illegal_reward).

    Single-opponent Bayesian rollout scorer. For stochastic opponents (e.g.
    `bluffer`, `random`), averages continuation outcomes over `n_stochastic_seeds`
    independent RNG seeds (default 20) to suppress 1-seed noise.
    """
    own_hand = game.hands[player]
    history = list(game.history)
    posterior = consistent_opponent_posterior(own_hand, history, player, opponent_name)
    is_stochastic = opponent_name in STOCHASTIC_BOTS
    n_seeds = max(1, int(n_stochastic_seeds)) if is_stochastic else 1
    opp_bots = [make_bot(opponent_name, s) for s in range(n_seeds)]
    self_bot = make_bot(rollout_bot, 0)

    cache: dict[Move, float] = {}
    results: list[float] = []
    for move in moves:
        if move is None or not game.is_legal(move):
            results.append(illegal_reward)
            continue
        if move in cache:
            results.append(cache[move])
            continue

        ev = 0.0
        if isinstance(move, Call):
            bid = game.current_bid
            assert bid is not None
            own_c = own_hand.count(bid.face)
            for h_opp, w in posterior:
                if own_c + h_opp.count(bid.face) < bid.quantity:
                    ev += w
        else:
            inv_seeds = 1.0 / n_seeds
            for h_opp, w in posterior:
                hands = (own_hand, h_opp) if player == 0 else (h_opp, own_hand)
                wins_h = 0
                for s_idx in range(n_seeds):
                    opp_bot = (
                        make_bot(opponent_name, s_idx * 1009 + sum(h_opp))
                        if is_stochastic
                        else opp_bots[0]
                    )
                    g = _clone_with_hands(hands, history)
                    g.apply(move)
                    while not g.over:
                        if g.turn == player:
                            g.apply(self_bot.move(g, player))
                        else:
                            g.apply(opp_bot.move(g, 1 - player))
                    if g.winner == player:
                        wins_h += 1
                ev += w * (wins_h * inv_seeds)

        cache[move] = ev
        results.append(ev)
    return results


def marginalized_opponent_posterior(
    own_hand: tuple[int, ...],
    history: list[tuple[int, Move]],
    player: int,
    bot_mix: tuple[str, ...] = ("bayesian", "probability", "honest"),
    bot_weights: tuple[float, ...] = (0.50, 0.25, 0.25),
) -> list[tuple[str, tuple[int, ...], float]]:
    """Joint Bayesian posterior P(bot, h_opp | visible history) over deterministic bots & hands.

    Uses STRICTLY information observable to `player` (own hand + public bid history).
    Never peeks at which hidden bot generated the game, so identical prompts always
    receive the exact same posterior and deterministic move EVs.

    If `history` is impossible under every `(bot, h_opp)` in `bot_mix x HAND_PRIORS`,
    falls back to the unconditioned prior `(bot_weights / sum(bot_weights)) x HAND_PRIORS`.
    """
    _validate_deterministic_mix(bot_mix, bot_weights)
    opp = 1 - player
    opp_checks: list[tuple[int, tuple[Bid, ...], int]] = []
    c_idx = -1
    our_bids: list[Bid] = []
    for who, move in history:
        m_idx = _CALL_IDX if isinstance(move, Call) else _BID_TO_IDX[move]
        if who == opp:
            opp_checks.append((c_idx, tuple(our_bids), m_idx))
        elif isinstance(move, Bid):
            our_bids.append(move)
        if isinstance(move, Bid):
            c_idx = m_idx

    if not opp_checks:
        w_sum = sum(bot_weights)
        return [
            (bname, h, (bw / w_sum) * prior)
            for bname, bw in zip(bot_mix, bot_weights)
            for h, _c, prior in HAND_PRIORS
        ]

    matches: list[tuple[str, tuple[int, ...], float]] = []
    total = 0.0
    for bname, bw in zip(bot_mix, bot_weights):
        if bw <= 0.0:
            continue
        for h_idx, (h_opp, _counts, prior) in enumerate(HAND_PRIORS):
            ok = True
            for chk_c, chk_our_bids, expected in opp_checks:
                if _deterministic_bot_move_idx(bname, h_idx, chk_c, chk_our_bids) != expected:
                    ok = False
                    break
            if ok:
                w = bw * prior
                matches.append((bname, h_opp, w))
                total += w

    if not matches or total <= 0.0:
        w_sum = sum(bot_weights)
        return [
            (bname, h, (bw / w_sum) * prior)
            for bname, bw in zip(bot_mix, bot_weights)
            for h, _c, prior in HAND_PRIORS
        ]
    inv = 1.0 / total
    return [(bname, h, w * inv) for bname, h, w in matches]


class _ExactBeliefContinuationSolver:
    """Exact imperfect-information belief-state backward induction solver.

    Computes exact optimal continuation win probability for `own_hand` against a
    joint belief over `(deterministic_bot, opponent_hand)`. After each observable
    opponent reply `m_opp`, conditions the joint belief on `m_opp` and chooses ONE
    single legal move for the entire conditioned belief on our next turn.

    Works in unnormalized probability-mass units `W*(state) = mass(S) * V*(state)`
    to avoid intermediate renormalization rounding error, with exact upper-bound
    branch-and-bound pruning (`acc + remaining <= best_w - eps`) and memoization.
    """

    def __init__(
        self,
        own_hand: tuple[int, ...],
        joint_post: list[tuple[str, tuple[int, ...], float]],
    ):
        self.own_hand = own_hand
        self.own_counts: tuple[int, ...] = tuple(own_hand.count(f) for f in range(1, 7))

        self.bot_kinds: list[int] = []  # 0=honest, 1=prob, 2=bayesian, 3=skeptical
        self.hand_idxs: list[int] = []
        self.weights: list[float] = []
        self.bit_of: list[int] = []

        kind_map = {
            "honest": 0,
            "probability": 1,
            "bayesian": 2,
            "skeptical": 3,
            "bold": 4,
            "pressure": 5,
        }
        bayes_mask = 0
        skep_mask = 0
        for bname, h_opp, w in joint_post:
            if bname not in DETERMINISTIC_BOTS:
                raise ValueError(f"non-deterministic bot in belief: {bname!r}")
            if w <= 0.0:
                continue
            state_idx = len(self.weights)
            k = kind_map[bname]
            self.bot_kinds.append(k)
            self.hand_idxs.append(_HAND_TO_IDX[h_opp])
            self.weights.append(w)
            bit = 1 << state_idx
            self.bit_of.append(bit)
            if k == 2:
                bayes_mask |= bit
            elif k == 3:
                skep_mask |= bit

        self.bayes_mask = bayes_mask
        self.skep_mask = skep_mask
        self.hist_dep_mask = bayes_mask | skep_mask
        self.n_states = len(self.weights)
        self.root_support: tuple[int, ...] = tuple(range(self.n_states))
        self.root_mask: int = (1 << self.n_states) - 1
        self.root_mass: float = sum(self.weights)

        self._honest_tbl = _static_bot_table("honest")
        self._prob_tbl = _static_bot_table("probability")
        self._bold_tbl = _static_bot_table("bold")
        self._pressure_tbl = _static_bot_table("pressure")

        # Move ordering: high-prob bids first; among bids with prob >= 0.5, try higher
        # bid indices first so strong shallow-tree moves tighten `best_w` immediately.
        self._bid_order_all: tuple[int, ...] = tuple(
            sorted(
                range(len(_ALL_BIDS)),
                key=lambda b_idx: (
                    -_PROB_TRUE_BY_NEED[
                        _BID_Q[b_idx] - self.own_counts[_BID_F_IDX[b_idx]]
                    ],
                    -b_idx
                    if _PROB_TRUE_BY_NEED[
                        _BID_Q[b_idx] - self.own_counts[_BID_F_IDX[b_idx]]
                    ]
                    >= 0.5
                    else b_idx,
                ),
            )
        )
        # Memoize exact unnormalized W*(c_idx, our_bids_key_or_none, support_mask).
        self._memo: dict[tuple[int, tuple[int, ...] | None, int], float] = {}

    def _partition_by_opp_reply(
        self,
        a_idx: int,
        support: tuple[int, ...],
        mask: int,
        next_bayes_w: np.ndarray | None,
        next_skep_w: np.ndarray | None,
    ) -> tuple[float, dict[int, tuple[list[int], int, float]], float]:
        """Apply our bid `a_idx`, partition `support` by observable opponent reply."""
        q = _BID_Q[a_idx]
        f_idx = _BID_F_IDX[a_idx]
        own_c = self.own_counts[f_idx]

        honest_row = self._honest_tbl[a_idx + 1]
        prob_row = self._prob_tbl[a_idx + 1]
        bold_row = self._bold_tbl[a_idx + 1]
        pressure_row = self._pressure_tbl[a_idx + 1]

        bayes_fast = _fast_tails_from_w(next_bayes_w) if next_bayes_w is not None else None
        bayes_exact = None
        skep_fast = _fast_tails_from_w(next_skep_w) if next_skep_w is not None else None
        skep_exact = None

        call_win_mass = 0.0
        bid_groups: dict[int, tuple[list[int], int, float]] = {}
        bid_total_mass = 0.0

        bot_kinds = self.bot_kinds
        hand_idxs = self.hand_idxs
        weights = self.weights
        bit_of = self.bit_of

        for i in support:
            k = bot_kinds[i]
            h_idx = hand_idxs[i]
            if k == 0:
                m_opp = honest_row[h_idx]
            elif k == 1:
                m_opp = prob_row[h_idx]
            elif k == 4:
                m_opp = bold_row[h_idx]
            elif k == 5:
                m_opp = pressure_row[h_idx]
            elif k == 2:
                m_opp = _bayesian_family_move_fast_or_tie(
                    h_idx, a_idx, bayes_fast, 0.0, None
                )
                if m_opp == -2:
                    if bayes_exact is None:
                        bayes_exact = _exact_tails_from_w(next_bayes_w)
                    m_opp = _bayesian_family_move_exact(
                        h_idx, a_idx, bayes_exact, 0.0, None
                    )
            else:
                m_opp = _bayesian_family_move_fast_or_tie(
                    h_idx, a_idx, skep_fast, SkepticalBot.CALL_MARGIN, 0.30
                )
                if m_opp == -2:
                    if skep_exact is None:
                        skep_exact = _exact_tails_from_w(next_skep_w)
                    m_opp = _bayesian_family_move_exact(
                        h_idx, a_idx, skep_exact, SkepticalBot.CALL_MARGIN, 0.30
                    )

            w = weights[i]
            if m_opp == _CALL_IDX:
                if own_c + _HAND_COUNTS[h_idx][f_idx] >= q:
                    call_win_mass += w
            else:
                bid_total_mass += w
                grp = bid_groups.get(m_opp)
                if grp is None:
                    bid_groups[m_opp] = ([i], bit_of[i], w)
                else:
                    grp_list, grp_mask, grp_mass = grp
                    grp_list.append(i)
                    bid_groups[m_opp] = (grp_list, grp_mask | bit_of[i], grp_mass + w)

        return call_win_mass, bid_groups, bid_total_mass

    def _call_win_mass(self, c_idx: int, support: tuple[int, ...]) -> float:
        q = _BID_Q[c_idx]
        f_idx = _BID_F_IDX[c_idx]
        own_c = self.own_counts[f_idx]
        hand_idxs = self.hand_idxs
        weights = self.weights
        win_mass = 0.0
        for i in support:
            if own_c + _HAND_COUNTS[hand_idxs[i]][f_idx] < q:
                win_mass += weights[i]
        return win_mass

    def _best_unnorm(
        self,
        c_idx: int,
        our_bid_idxs: tuple[int, ...],
        support: tuple[int, ...],
        mask: int,
        support_mass: float,
        bayes_w: np.ndarray | None,
        skep_w: np.ndarray | None,
    ) -> float:
        """Exact optimal unnormalized value W*(c_idx, our_bid_idxs, support)."""
        has_bayes = bool(mask & self.bayes_mask)
        has_skep = bool(mask & self.skep_mask)
        memo_key = (c_idx, our_bid_idxs if (has_bayes or has_skep) else None, mask)
        cached = self._memo.get(memo_key)
        if cached is not None:
            return cached

        best_w = -1.0
        if c_idx >= 0:
            best_w = self._call_win_mass(c_idx, support)
            if c_idx == len(_ALL_BIDS) - 1 or best_w >= support_mass - 1e-15:
                self._memo[memo_key] = best_w
                return best_w

        for a_idx in self._bid_order_all:
            if a_idx <= c_idx:
                continue
            next_bayes_w = bayes_w * _BAYES_LIK_MAT[a_idx] if has_bayes else None
            next_skep_w = skep_w * _SKEP_LIK_MAT[a_idx] if has_skep else None

            call_win, bid_groups, rem_mass = self._partition_by_opp_reply(
                a_idx, support, mask, next_bayes_w, next_skep_w
            )
            acc = call_win
            if acc + rem_mass <= best_w - 1e-12:
                continue

            next_our_bid_idxs = our_bid_idxs + (a_idx,)
            if len(bid_groups) > 1:
                ordered_groups = sorted(
                    bid_groups.items(), key=lambda item: item[1][2], reverse=True
                )
            else:
                ordered_groups = bid_groups.items()

            for m_opp_idx, (sub_list, sub_mask, sub_mass) in ordered_groups:
                sub_val = self._best_unnorm(
                    m_opp_idx,
                    next_our_bid_idxs,
                    tuple(sub_list),
                    sub_mask,
                    sub_mass,
                    next_bayes_w if (sub_mask & self.bayes_mask) else None,
                    next_skep_w if (sub_mask & self.skep_mask) else None,
                )
                acc += sub_val
                rem_mass -= sub_mass
                if acc + rem_mass <= best_w - 1e-12:
                    break
            else:
                if acc > best_w:
                    best_w = acc
                    if best_w >= support_mass - 1e-15:
                        break

        self._memo[memo_key] = best_w
        return best_w

    def score_move(
        self,
        move: Move,
        c_idx: int,
        our_bids: tuple[Bid, ...],
    ) -> float:
        """Exact Q*(root_belief, move) in [0.0, 1.0] (no cross-move pruning at root)."""
        if self.root_mass <= 0.0:
            return 0.0
        if isinstance(move, Call):
            assert c_idx >= 0
            return self._call_win_mass(c_idx, self.root_support) / self.root_mass

        a_idx = _BID_TO_IDX[move]
        our_bid_idxs = tuple(_BID_TO_IDX[b] for b in our_bids)
        next_our_bid_idxs = our_bid_idxs + (a_idx,)

        next_bayes_w = None
        if self.root_mask & self.bayes_mask:
            next_bayes_w = _weights_for_opp_bids(our_bids, _BAYES_LIK_MAT) * _BAYES_LIK_MAT[a_idx]
        next_skep_w = None
        if self.root_mask & self.skep_mask:
            next_skep_w = _weights_for_opp_bids(our_bids, _SKEP_LIK_MAT) * _SKEP_LIK_MAT[a_idx]

        call_win, bid_groups, _rem = self._partition_by_opp_reply(
            a_idx, self.root_support, self.root_mask, next_bayes_w, next_skep_w
        )
        acc = call_win
        for m_opp_idx, (sub_list, sub_mask, sub_mass) in bid_groups.items():
            acc += self._best_unnorm(
                m_opp_idx,
                next_our_bid_idxs,
                tuple(sub_list),
                sub_mask,
                sub_mass,
                next_bayes_w if (sub_mask & self.bayes_mask) else None,
                next_skep_w if (sub_mask & self.skep_mask) else None,
            )
        return acc / self.root_mass


def score_moves_from_belief_exact(
    own_hand: tuple[int, ...],
    current_bid: Bid | None,
    our_bids: tuple[Bid, ...],
    joint_belief: list[tuple[str, tuple[int, ...], float]],
    moves: list[Move | None],
    illegal_reward: float = -1.0,
) -> list[float]:
    """Score candidate moves using exact belief-state optimal continuation from an explicit belief.

    Useful both internally and for unit-testing exact Bellman values on small
    explicit belief states.
    """
    c_idx = -1 if current_bid is None else _BID_TO_IDX[current_bid]
    solver = _ExactBeliefContinuationSolver(own_hand, joint_belief)
    cache: dict[Move, float] = {}
    results: list[float] = []
    for move in moves:
        if move is None:
            results.append(illegal_reward)
            continue
        if isinstance(move, Call):
            if current_bid is None:
                results.append(illegal_reward)
                continue
        else:
            if not (1 <= move.quantity <= TOTAL_DICE and 1 <= move.face <= 6):
                results.append(illegal_reward)
                continue
            if current_bid is not None and not (move > current_bid):
                results.append(illegal_reward)
                continue
        if move in cache:
            results.append(cache[move])
            continue
        val = solver.score_move(move, c_idx, our_bids)
        cache[move] = val
        results.append(val)
    return results


def score_moves_marginalized_bayesian(
    game: LiarsDice,
    player: int,
    moves: list[Move | None],
    bot_mix: tuple[str, ...] = ("bayesian", "probability", "honest"),
    bot_weights: tuple[float, ...] = (0.50, 0.25, 0.25),
    rollout_bot: str = "bayesian",
    illegal_reward: float = -1.0,
) -> list[float]:
    """Reference marginalized scorer assuming `rollout_bot` finishes the round for `player`.

    Uses the exact same observable joint posterior P(bot, h_opp | visible history)
    as `score_moves_marginalized_exact`, but evaluates continuation play by rolling
    out `rollout_bot` (default `BayesianBot`) instead of exact belief-state optimal
    continuation. Kept as an explicit reference/baseline.
    """
    _validate_deterministic_mix(bot_mix, bot_weights)
    own_hand = game.hands[player]
    history = list(game.history)
    joint_post = marginalized_opponent_posterior(
        own_hand, history, player, bot_mix=bot_mix, bot_weights=bot_weights
    )
    opp_bots = {bname: make_bot(bname, 0) for bname in bot_mix}
    self_bot = make_bot(rollout_bot, 0)

    cache: dict[Move, float] = {}
    results: list[float] = []
    for move in moves:
        if move is None or not game.is_legal(move):
            results.append(illegal_reward)
            continue
        if move in cache:
            results.append(cache[move])
            continue

        ev = 0.0
        if isinstance(move, Call):
            bid = game.current_bid
            assert bid is not None
            own_c = own_hand.count(bid.face)
            for _bname, h_opp, w in joint_post:
                if own_c + h_opp.count(bid.face) < bid.quantity:
                    ev += w
        else:
            for bname, h_opp, w in joint_post:
                opp_bot = opp_bots[bname]
                hands = (own_hand, h_opp) if player == 0 else (h_opp, own_hand)
                g = _clone_with_hands(hands, history)
                g.apply(move)
                while not g.over:
                    if g.turn == player:
                        g.apply(self_bot.move(g, player))
                    else:
                        g.apply(opp_bot.move(g, 1 - player))
                if g.winner == player:
                    ev += w

        cache[move] = ev
        results.append(ev)
    return results


def score_moves_marginalized_exact(
    game: LiarsDice,
    player: int,
    moves: list[Move | None],
    bot_mix: tuple[str, ...] = ("bayesian", "probability", "honest"),
    bot_weights: tuple[float, ...] = (0.50, 0.25, 0.25),
    illegal_reward: float = -1.0,
) -> list[float]:
    """Exact belief-state optimal continuation win rate in [0, 1] over observable history.

    Exact ONLY under the assumptions documented in the module docstring:
    single-round 5v5 Liar's Dice, i.i.d. uniform 5-die `HAND_PRIORS`, and
    deterministic opponent policies in `bot_mix` with prior `bot_weights`.
    """
    _validate_deterministic_mix(bot_mix, bot_weights)
    if not game.over and game.turn != player:
        raise ValueError(f"game.turn={game.turn} does not match player={player}")

    own_hand = game.hands[player]
    history = list(game.history)
    our_bids = tuple(m for who, m in history if who == player and isinstance(m, Bid))
    current_bid = game.current_bid
    c_idx = -1 if current_bid is None else _BID_TO_IDX[current_bid]

    has_legal = any(m is not None and game.is_legal(m) for m in moves)
    if not has_legal:
        return [illegal_reward for _ in moves]

    joint_post = marginalized_opponent_posterior(
        own_hand, history, player, bot_mix=bot_mix, bot_weights=bot_weights
    )
    solver = _ExactBeliefContinuationSolver(own_hand, joint_post)

    cache: dict[Move, float] = {}
    results: list[float] = []
    for move in moves:
        if move is None or not game.is_legal(move):
            results.append(illegal_reward)
            continue
        if move in cache:
            results.append(cache[move])
            continue
        ev = solver.score_move(move, c_idx, our_bids)
        cache[move] = ev
        results.append(ev)
    return results


def score_moves_marginalized(
    game: LiarsDice,
    player: int,
    moves: list[Move | None],
    bot_mix: tuple[str, ...] = ("bayesian", "probability", "honest"),
    bot_weights: tuple[float, ...] = (0.50, 0.25, 0.25),
    rollout_bot: str = "bayesian",
    illegal_reward: float = -1.0,
    continuation: str = "exact",
) -> list[float]:
    """Expected win rate in [0, 1] marginalized over hidden opponent identity & hand.

    Depends ONLY on `(own_hand, history)` visible to `player`, guaranteeing that
    one prompt has one deterministic optimal answer.

    Args:
        continuation: `"exact"` (default) uses exact belief-state optimal
            continuation under the documented deterministic-mix assumptions;
            `"bayesian"` uses the reference `rollout_bot` continuation.
    """
    if continuation == "exact":
        return score_moves_marginalized_exact(
            game,
            player,
            moves,
            bot_mix=bot_mix,
            bot_weights=bot_weights,
            illegal_reward=illegal_reward,
        )
    if continuation == "bayesian":
        return score_moves_marginalized_bayesian(
            game,
            player,
            moves,
            bot_mix=bot_mix,
            bot_weights=bot_weights,
            rollout_bot=rollout_bot,
            illegal_reward=illegal_reward,
        )
    raise ValueError(
        f"unknown continuation={continuation!r}; expected 'exact' or 'bayesian'"
    )
