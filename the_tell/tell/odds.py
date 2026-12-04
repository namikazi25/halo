from itertools import combinations_with_replacement
from math import comb, factorial

from tell.game import DICE_PER_PLAYER
from tell.moves import Bid

P_FACE = 1 / 6


def _build_hand_priors() -> tuple[tuple[tuple[int, ...], tuple[int, ...], float], ...]:
    """All 252 sorted 5-die hands with (hand, counts_1_to_6, exact_prior_prob)."""
    n_fac = factorial(DICE_PER_PLAYER)
    denom = 6 ** DICE_PER_PLAYER
    out = []
    for hand in combinations_with_replacement(range(1, 7), DICE_PER_PLAYER):
        counts = tuple(hand.count(f) for f in range(1, 7))
        perms = n_fac
        for c in counts:
            perms //= factorial(c)
        out.append((hand, counts, perms / denom))
    return tuple(out)


HAND_PRIORS = _build_hand_priors()


def prob_true(bid: Bid, own_hand: tuple[int, ...],
              unknown_dice: int = DICE_PER_PLAYER) -> float:
    need = bid.quantity - own_hand.count(bid.face)
    if need <= 0:
        return 1.0          # your own dice already cover the bid
    if need > unknown_dice:
        return 0.0          # impossible even if every hidden die matched
    return sum(
        comb(unknown_dice, k) * P_FACE**k * (1 - P_FACE) ** (unknown_dice - k)
        for k in range(need, unknown_dice + 1)
    )


def is_bluff(bid: Bid, own_hand: tuple[int, ...]) -> bool:
    return prob_true(bid, own_hand) < 0.5