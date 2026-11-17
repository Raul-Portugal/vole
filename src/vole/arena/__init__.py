"""Arenas: named zones on the floor and the pixel-to-centimetre scale."""

from .model import (
    Arena,
    barnes_maze,
    light_dark_box,
    open_field,
    place_preference,
    plus_maze,
    t_maze,
    water_maze,
    y_maze,
    zero_maze,
)

__all__ = ["Arena", "barnes_maze", "light_dark_box", "open_field", "place_preference", "plus_maze", "t_maze", "water_maze", "y_maze", "zero_maze"]
