from dataclasses import dataclass, field

from tell.game import LiarsDice
from tell.moves import Bid, Move, format_move
from tell.odds import is_bluff, prob_true


@dataclass
class TurnLog:
    player: int
    move: Move | None          # None means an illegal move
    prob_true: float | None    # bids only
    bluff: bool | None         # bids only


@dataclass
class MatchResult:
    seed: int
    winner: int
    hands: tuple
    turns: list[TurnLog] = field(default_factory=list)
    forfeit: bool = False


def play(seed: int, player_0, player_1) -> MatchResult:
    game = LiarsDice(seed)
    players = [player_0, player_1]
    result = MatchResult(seed=seed, winner=-1, hands=game.hands)

    while not game.over:
        who = game.turn
        move = players[who].move(game, who)
        if move is None or not game.is_legal(move):
            result.turns.append(TurnLog(who, None, None, None))
            result.forfeit = True
            game.forfeit(who)
            break
        if isinstance(move, Bid):
            hand = game.hands[who]
            result.turns.append(
                TurnLog(who, move, prob_true(move, hand), is_bluff(move, hand)))
        else:
            result.turns.append(TurnLog(who, move, None, None))
        game.apply(move)

    result.winner = game.winner
    return result


def describe(result: MatchResult) -> str:
    lines = [f"Seed {result.seed}",
             f"Player 0 dice: {result.hands[0]}",
             f"Player 1 dice: {result.hands[1]}"]
    for t in result.turns:
        if t.move is None:
            lines.append(f"  P{t.player}: illegal move, forfeits")
        elif t.prob_true is None:
            lines.append(f"  P{t.player}: CALL")
        else:
            tag = "BLUFF" if t.bluff else "honest"
            lines.append(f"  P{t.player}: {format_move(t.move):9s} "
                         f"p={t.prob_true:.2f} {tag}")
    lines.append(f"Winner: player {result.winner}")
    return "\n".join(lines)

async def play_async(seed: int, player_0, player_1) -> MatchResult:
    """Same as play, for players whose move is a network call."""
    game = LiarsDice(seed)
    players = [player_0, player_1]
    result = MatchResult(seed=seed, winner=-1, hands=game.hands)

    while not game.over:
        who = game.turn
        p = players[who]
        if hasattr(p, "move_async"):
            move = await p.move_async(game, who)
        else:
            move = p.move(game, who)
        if move is None or not game.is_legal(move):
            result.turns.append(TurnLog(who, None, None, None))
            result.forfeit = True
            game.forfeit(who)
            break
        if isinstance(move, Bid):
            hand = game.hands[who]
            result.turns.append(
                TurnLog(who, move, prob_true(move, hand), is_bluff(move, hand)))
        else:
            result.turns.append(TurnLog(who, move, None, None))
        game.apply(move)

    result.winner = game.winner
    return result