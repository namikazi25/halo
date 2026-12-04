import re
from dataclasses import dataclass

@dataclass(frozen=True, order=True)
class Bid:
    """A bid in the game of Tell."""
    quantity: int
    face: int

@dataclass(frozen=True, order=True)
class Call:
    pass

Move = Bid | Call

_BID = re.compile(r"BID (\d{1,2}) ([1-6])")

def parse(text: str) -> Move | None: 
    text = text.strip().upper()
    if text == "CALL":
        return Call()

    match = _BID.fullmatch(text)
    if match:
        return Bid(int(match.group(1)), int(match.group(2)))
    return None

def format_move(move: Move) -> str:
    if isinstance(move, Call):
        return "CALL"
    return f"BID {move.quantity} {move.face}"