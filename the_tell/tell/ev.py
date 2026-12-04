"""Low-variance expected win-rate evaluation of moves using exact 252-hand Bayes posteriors.

Uses ONLY information observable to `player` (own hand + public bid history +
opponent policy). Never peeks at the opponent's actual hidden dice.
"""
from tell.bots import make_bot
from tell.game import LiarsDice
from tell.moves import Bid, Call, Move
from tell.odds import HAND_PRIORS

DETERMINISTIC_BOTS = {"honest", "probability", "bayesian"}


def _clone_with_hands(hands: tuple[tuple[int, ...], tuple[int, ...]],
                      history: list[tuple[int, Move]]) -> LiarsDice:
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

    bot = make_bot(opponent_name, 0)
    matches: list[tuple[tuple[int, ...], float]] = []
    total = 0.0
    for h_opp, _counts, prior in HAND_PRIORS:
        hands = (own_hand, h_opp) if player == 0 else (h_opp, own_hand)
        g = LiarsDice(0)
        g.hands = hands
        ok = True
        for who, move in history:
            if who == opp:
                if bot.move(g, opp) != move:
                    ok = False
                    break
            g.apply(move)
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
) -> list[float]:
    """Expected win rate in [0, 1] for each candidate move (or illegal_reward)."""
    own_hand = game.hands[player]
    history = list(game.history)
    posterior = consistent_opponent_posterior(own_hand, history, player, opponent_name)
    opp_bot = make_bot(opponent_name, 0)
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
            for h_opp, w in posterior:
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
