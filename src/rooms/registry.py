from .base import BaseRoom
from .gin_rummy import GinRummyRoom
from .liars_dice import LiarsDiceRoom
from .leduc_poker import LeducPokerRoom
from .intercode import IntercodeRoom

ROOM_REGISTRY: dict[str, BaseRoom] = {
    "gin_rummy": [GinRummyRoom, 3],
    "liars_dice": [LiarsDiceRoom, 10],
    "leduc_poker": [LeducPokerRoom, 10],
    "intercode": [IntercodeRoom, 20],
}