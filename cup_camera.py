"""
Check with the RealSense depth camera whether a cup is where we expect it.

The robot holds the camera above a cup's spot (CUP_LOOK_POSES in csc376_a4.py).
A depth image holds a distance [m] for every pixel, or 0 where the camera could not
measure. Seen from our camera poses, a cup shows up as a HOLE: an area with no
reading within 1 m (see the `img` file: the blank area in the middle of each map).
An empty spot shows the table, which the camera reads everywhere.

We look at it the way Drew's text map does: the image is split into cells of
10 x 20 pixels, and each cell becomes a character by how many of its 200 pixels
have a reading within 1 m (" .:nhBXWW": blank = almost none, W = almost all).

  * EMPTY spot: mostly W's with some B's.
  * CUP there: a patch of blank cells (" " or ".") in the middle.

So we count the BLANK CELLS in the middle of the map. A B cell is still 63-75% read,
so it never counts as blank: an empty spot gives about 0 blank cells, a cup about
a quarter of the middle or more (Drew's maps in `img`).

Only the middle counts: the left edge of a RealSense depth image never has readings,
and the bottom rows vary (in `img` they are blank with or without a cup).

    camera = open_camera()            # None if there is no camera: then no checking
    if camera.cup_present("cup 1"):
        ... grab it ...
    camera.stop()

Check the numbers with   python cup_camera.py   (with and without a cup).
"""

import numpy as np

# A cup is there when at least this share of the middle cells is blank.
# Drew's cup maps give 27-30%; an empty spot (W's and B's) gives about 0%.
CUP_BLANK_FRACTION = 0.10

FAR = 1.0                  # a reading this far or farther counts as "no reading" [m] (as in the text map)
CELL = (20, 10)            # cell size in pixels (rows, columns), as in the text map
BLANK_BELOW = 50           # a cell is blank with fewer readings than this (out of 200): " " or "."
MIDDLE_ROWS = (4, 18)      # middle of the map, in cells: y 80-359 ...
MIDDLE_COLS = (16, 48)     # ... and x 160-479 of the 640 x 480 image
WARMUP_FRAMES = 15         # skip the first frames while the camera's exposure settles
FRAMES = 5                 # take the median over a few frames: one noisy frame does not decide
CHARS = " .:nhBXWW"


def cell_counts(depth_m):
    """For every 10 x 20 pixel cell: how many pixels have a reading within FAR (0-200)."""
    near = (depth_m > 0) & (depth_m < FAR)
    h, w = near.shape
    ch, cw = CELL
    return near[:h - h % ch, :w - w % cw].reshape(h // ch, ch, w // cw, cw).sum(axis=(1, 3))


def blank_fraction(depth_m):
    """Share (0..1) of the middle cells that are blank (fewer than BLANK_BELOW readings)."""
    middle = cell_counts(depth_m)[MIDDLE_ROWS[0]:MIDDLE_ROWS[1], MIDDLE_COLS[0]:MIDDLE_COLS[1]]
    return float(np.mean(middle < BLANK_BELOW))


def is_cup(fraction, threshold=CUP_BLANK_FRACTION):
    return fraction >= threshold


def text_map(depth_m):
    """Drew's text picture of a depth image: one character per cell, blank = no readings."""
    return "\n".join("".join(CHARS[min(c // 25, 8)] for c in row) for row in cell_counts(depth_m))


class CupCamera:
    """The RealSense depth stream, opened once and kept open for the whole task."""

    def __init__(self, width=640, height=480, fps=30):
        self.size = (width, height, fps)
        self.pipeline = None

    def start(self):
        import pyrealsense2 as rs   # imported here, so the task still runs without it

        self.pipeline = rs.pipeline()
        config = rs.config()
        w, h, fps = self.size
        config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        self.pipeline.start(config)
        for _ in range(WARMUP_FRAMES):
            self.pipeline.wait_for_frames()
        return self

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

    def depth_image(self):
        """One depth image in metres (2-D numpy array; 0 = no reading)."""
        depth = self.pipeline.wait_for_frames().get_depth_frame()
        return np.asanyarray(depth.get_data()) * depth.get_units()

    def measure(self):
        """Median blank-cell fraction over FRAMES frames."""
        return float(np.median([blank_fraction(self.depth_image()) for _ in range(FRAMES)]))

    def cup_present(self, name="cup"):
        fraction = self.measure()
        found = is_cup(fraction)
        print(f"Camera: {name}: {fraction:.0%} of the middle cells are blank -> "
              f"{'cup found' if found else 'NO cup'} (cup if at least {CUP_BLANK_FRACTION:.0%})")
        return found


def open_camera():
    """
    Start the camera, or return None (with a message) if it cannot be used:
    pyrealsense2 not installed or no camera plugged in. The task then grabs every
    cup without checking.
    """
    try:
        return CupCamera().start()
    except Exception as e:   # ImportError, or RuntimeError "No device connected"
        print(f"Camera not available ({e}); grabbing every cup without checking")
        return None


if __name__ == "__main__":
    # Calibration: put the robot at a camera pose, then press Enter with a cup there
    # and again with the spot empty. CUP_BLANK_FRACTION should lie between the two.
    camera = CupCamera().start()
    try:
        while True:
            input("Press Enter to measure (Ctrl+C to stop)")
            print(text_map(camera.depth_image()))
            f = camera.measure()
            print(f"Blank cells in the middle: {f:.0%} -> {'cup' if is_cup(f) else 'no cup'} "
                  f"with CUP_BLANK_FRACTION = {CUP_BLANK_FRACTION:.0%}")
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
