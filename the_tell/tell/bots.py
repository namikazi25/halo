from functools import lru_cache
import random

from tell.game import DICE_PER_PLAYER, LiarsDice, TOTAL_DICE
from tell.moves import Bid, Call, Move
from tell.odds import HAND_PRIORS, prob_true


@lru_cache(maxsize=None)
def _bid_probs_for_all_hands(bid: Bid) -> tuple[float, ...]:
    return tuple(prob_true(bid, hand) for hand, _, _ in HAND_PRIORS)


@lru_cache(maxsize=65536)
def _cached_face_marginals(opp_bids: tuple[Bid, ...], bluff_eps: float) -> tuple[tuple[float, ...], ...]:
    weights = [prior for _, _, prior in HAND_PRIORS]
    for bid in opp_bids:
        probs = _bid_probs_for_all_hands(bid)
        weights = [w * (p + bluff_eps) for w, p in zip(weights, probs)]
    total = sum(weights)
    inv_total = 1.0 / total if total > 0 else 1.0
    marginals = [[0.0] * (DICE_PER_PLAYER + 1) for _ in range(6)]
    for (_, counts, _), w in zip(HAND_PRIORS, weights):
        p = w * inv_total
        for face_idx in range(6):
            marginals[face_idx][counts[face_idx]] += p
    return tuple(tuple(row) for row in marginals)


def legal_bids(game: LiarsDice) -> list[Bid]:
    return [
        Bid(q, f)
        for q in range(1, TOTAL_DICE + 1)
        for f in range(1, 7)
        if game.is_legal(Bid(q, f))
    ]


class RandomBot:
    """Picks any legal move. The floor."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def move(self, game: LiarsDice, player: int) -> Move:
        options: list[Move] = legal_bids(game)
        if game.is_legal(Call()):
            options.append(Call())
        return self.rng.choice(options)


class HonestBot:
    """Never bluffs. Makes the smallest raise it believes, else calls."""

    def __init__(self, seed: int = 0):
        pass

    def move(self, game: LiarsDice, player: int) -> Move:
        hand = game.hands[player]
        honest = [b for b in legal_bids(game) if prob_true(b, hand) >= 0.5]
        return min(honest) if honest else Call()


class ProbabilityBot:
    """Compares the odds of calling against the odds of its best raise."""

    def __init__(self, seed: int = 0):
        pass

    def move(self, game: LiarsDice, player: int) -> Move:
        hand = game.hands[player]
        bids = legal_bids(game)
        if game.current_bid is None:
            return max(bids, key=lambda b: (prob_true(b, hand), b))
        if not bids:
            return Call()
        best = max(bids, key=lambda b: (prob_true(b, hand), (-b.quantity, -b.face)))
        p_call_wins = 1 - prob_true(game.current_bid, hand)
        return Call() if p_call_wins > prob_true(best, hand) else best


class BayesianBot:
    """Updates an exact 252-hand posterior from the opponent's bids.

    Because it treats opponent bids as evidence of their dice, it beats
    prior-only bots — and is genuinely exploitable by well-timed bluffs.
    """

    BLUFF_EPS = 0.05

    def __init__(self, seed: int = 0):
        pass

    def _face_marginals(self, game: LiarsDice, player: int) -> tuple[tuple[float, ...], ...]:
        opp = 1 - player
        opp_bids = tuple(m for who, m in game.history if who == opp and isinstance(m, Bid))
        return _cached_face_marginals(opp_bids, self.BLUFF_EPS)

    @staticmethod
    def _post_prob_true(bid: Bid, own_counts: tuple[int, ...],
                        marginals: tuple[tuple[float, ...], ...]) -> float:
        need = bid.quantity - own_counts[bid.face - 1]
        if need <= 0:
            return 1.0
        if need > DICE_PER_PLAYER:
            return 0.0
        dist = marginals[bid.face - 1]
        return sum(dist[k] for k in range(need, DICE_PER_PLAYER + 1))

    def move(self, game: LiarsDice, player: int) -> Move:
        hand = game.hands[player]
        own_counts = tuple(hand.count(f) for f in range(1, 7))
        bids = legal_bids(game)
        if game.current_bid is None:
            return max(bids, key=lambda b: (prob_true(b, hand), b))
        if not bids:
            return Call()

        marginals = self._face_marginals(game, player)
        best = max(
            bids,
            key=lambda b: (self._post_prob_true(b, own_counts, marginals),
                           (-b.quantity, -b.face)),
        )
        p_call_wins = 1.0 - self._post_prob_true(game.current_bid, own_counts, marginals)
        p_best = self._post_prob_true(best, own_counts, marginals)
        return Call() if p_call_wins > p_best else best


BOTS = {
    "random": RandomBot,
    "honest": HonestBot,
    "probability": ProbabilityBot,
    "bayesian": BayesianBot,
}


def make_bot(name: str, seed: int = 0):
    return BOTS[name](seed)