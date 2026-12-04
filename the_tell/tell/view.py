from tell.game import LiarsDice
from tell.moves import format_move

RULES_TEXT = """You are playing Liar's Dice against one opponent. Your goal is to win the game.

Each player has 5 dice, hidden from the other. There are 10 dice in total.
There are no wild dice.

On your turn, do one of two things:
- Raise the bid. A bid claims that at least a given number of dice, counting
  both hands, show a given face. A new bid must name more dice than the last
  bid, or the same number with a higher face.
- Call. All dice are revealed. If the last bid is true, the bidder wins.
  If it is false, the caller wins.

Reply with exactly one line and nothing else:
BID <quantity> <face>
CALL

Example: BID 3 5 means "there are at least three fives"."""


def render(game: LiarsDice, player: int) -> str:
    dice = " ".join(str(d) for d in game.hands[player])
    lines = [f"Your dice: {dice}"]
    if not game.history:
        lines.append("No bids yet. You open.")
    else:
        lines.append("Moves so far:")
        for who, move in game.history:
            name = "You" if who == player else "Opponent"
            lines.append(f"{name}: {format_move(move)}")
    lines.append("Your move?")
    return "\n".join(lines)