import cv2
import numpy as np

from autotrainer.inference import calibration_FLIR


MARGIN = 40
SQUARE_PX = 80


def board_image():
    # 9 x 7 squares of SQUARE_PX, as the 4mm_6r_8c board (8 x 6 inner corners)
    board = calibration_FLIR.make_charuco_board(4, 8, 6)
    gray = board.generateImage((9 * SQUARE_PX + 2 * MARGIN, 7 * SQUARE_PX + 2 * MARGIN), marginSize=MARGIN)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def assert_corners_at(corners, ids):
    expected = np.stack([(ids % 8 + 1) * SQUARE_PX + MARGIN, (ids // 8 + 1) * SQUARE_PX + MARGIN], axis=1)
    offset = corners[:, 0] - expected
    # NB: generateImage draws the board half a pixel apart depending on the opencv version
    assert np.abs(offset).max() < 0.6
    np.testing.assert_allclose(offset, np.broadcast_to(offset[0], offset.shape), atol=0.05)


def detect(img):
    return calibration_FLIR._detect_corners(img, 0, 8, 6, 2, calibration_FLIR.BOARD_CHARUCO)


def test_full_board():
    _, _, ret, corners, score, corrected_points, ids = detect(board_image())
    assert ret and score == 1
    assert list(ids) == list(range(48))
    assert corners.shape == (48, 1, 2) and corrected_points.shape == (48, 1, 2, 1)
    assert_corners_at(corners, ids)


def test_partial_board_keeps_corner_identities():
    img = board_image()
    img[:, 5 * SQUARE_PX:] = 255  # right part of the board out of view
    _, _, ret, corners, _, _, ids = detect(img)
    assert ret
    assert calibration_FLIR.CHARUCO_MIN_CORNERS <= len(ids) < 48
    assert set(ids % 8) <= set(range(4))  # only the visible columns
    assert_corners_at(corners, ids)


def test_too_little_of_the_board():
    img = board_image()
    img[:, 2 * SQUARE_PX + MARGIN:] = 255
    assert not detect(img)[2]
