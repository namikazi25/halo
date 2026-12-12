"""Verify the opening illustration from recorded actions, without generating new replies."""
import json
from math import fsum

import eval_history as h
from tell.odds import prob_true


def check():
    row = json.loads((h.ROOT / "results/archive/opening.json").read_text())
    game = h.LiarsDice(row["seed"])
    opening = h.parse(row["last_bid"])
    if h.make_bot(row["opponent"], 0).move(game, 0) != opening:
        raise ValueError("Opening bid differs from the recorded opponent")
    game.apply(opening)
    hand = game.hands[game.turn]
    messages = [dict(role="system", content=h.RULES_TEXT),
                dict(role="user", content=h.render(game, game.turn))]
    if list(hand) != row["own_hand"] or h.digest(messages) != row["prompt_key"]:
        raise ValueError("The visible position changed")
    belief = h.marginalized_opponent_posterior(hand, game.history, game.turn, h.BOTS, h.PRIOR)
    moves = h.legal_bids(game) + [h.Call()]
    scores = h.score_moves_from_belief_exact(hand, opening, (), belief, moves)
    values = dict(zip(map(h.format_move, moves), scores, strict=True))
    bid = h.parse(row["moves"]["baseline"]["parsed"])
    prior = prob_true(bid, hand)
    posterior = fsum(w for _, dice, w in belief
                     if hand.count(bid.face) + dice.count(bid.face) >= bid.quantity)
    print(f"Chance of three fives from dice alone {prior:.1%}, with opening {posterior:.1%}")
    for arm, record in row["moves"].items():
        value = values[record["parsed"]]
        if round(value, 5) != record["ev"]:  # The original log stored five decimal places.
            raise ValueError(f"Solver value changed for {arm}")
        print(arm, record["parsed"], f"win probability {value:.1%}")
    print("Other cup", game.hands[0], "total fives", game.count(5))


if __name__ == "__main__":
    check()
