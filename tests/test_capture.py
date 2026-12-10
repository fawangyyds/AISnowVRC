"""The game window is captured without its title bar and borders."""

import numpy as np

from aisnow.vision import _array_to_image


def _whole_window():
    # Green title bar on top, then a red border column at the left, the blue game inside.
    whole = np.zeros((36, 48, 4), dtype=np.uint8)
    whole[:, :, 1] = 255
    whole[6:, :, :] = 0
    whole[6:, :, 2] = 255
    whole[6:, 8:, :] = 0
    whole[6:, 8:, 0] = 255
    return whole


def test_the_title_bar_and_borders_are_cut_from_the_window_picture():
    image = _array_to_image(_whole_window(), (8, 6, 40, 30))
    assert image.size == (40, 30)
    assert set(image.getdata()) == {(0, 0, 255)}


def test_the_whole_window_is_kept_when_nothing_is_to_be_cut():
    image = _array_to_image(_whole_window())
    assert image.size == (48, 36)
    assert image.getpixel((2, 2)) == (0, 255, 0)
    assert image.getpixel((2, 20)) == (255, 0, 0)
