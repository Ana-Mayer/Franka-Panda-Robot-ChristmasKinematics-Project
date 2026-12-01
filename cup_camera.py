"""
Check with the RealSense depth camera whether a cup is where we expect it.

The robot holds the camera above a cup's spot (CUP_LOOK_POSES in csc376_a4.py).
A depth image holds a distance [m] for every pixel, or 0 where the camera could not
measure. Seen from our camera poses, a cup shows up as a HOLE: an area with no
reading within 1 m (see the `img` file: the blank area in the middle of each map).
An empty spot shows the table, which the camera reads everywhere.

So we measure the HOLE FRACTION: the share of pixels in the middle of the image
with no reading within 1 m. A big hole means a cup is there.

Only the middle of the image counts: the left edge of a RealSense depth image never
has readings, and the bottom rows vary (in `img` they are blank with or without
a cup in the middle).

    camera = open_camera()            # None if there is no camera: then no checking
    if camera.cup_present("cup 1"):
        ... grab it ...
    camera.stop()

Calibrate CUP_HOLE_FRACTION with   python cup_camera.py   (with and without a cup).
"""

import numpy as np

# A cup is there when at least this share of the middle of the image has no reading.
# Drew's maps (img) give 27% with a cup at all three camera poses. Measure an EMPTY
# spot too and set this halfway between the two.
CUP_HOLE_FRACTION = 0.15

FAR = 1.0                  # a reading this far or farther counts as "no reading" [m] (as in the text map)
MIDDLE_ROWS = (80, 360)    # y range of the middle of the 640 x 480 image [pixels]
MIDDLE_COLS = (160, 480)   # x range
WARMUP_FRAMES = 15         # skip the first frames while the camera's exposure settles
FRAMES = 5                 # take the median over a few frames: one noisy frame does not decide


def hole_fraction(depth_m):
    """Share (0..1) of the middle of a depth image [m] with no reading within FAR."""
    middle = depth_m[MIDDLE_ROWS[0]:MIDDLE_ROWS[1], MIDDLE_COLS[0]:MIDDLE_COLS[1]]
    return float(np.mean((middle <= 0) | (middle >= FAR)))


def is_cup(fraction, threshold=CUP_HOLE_FRACTION):
    return fraction >= threshold


def text_map(depth_m):
    """
    Drew's text picture of a depth image, computed with numpy: one character per
    10 x 20 pixels, darker = more pixels with a reading within FAR, blank = none.
    """
    near = (depth_m > 0) & (depth_m < FAR)
    h, w = near.shape
    counts = near[:h - h % 20, :w - w % 10].reshape(h // 20, 20, w // 10, 10).sum(axis=(1, 3))
    chars = " .:nhBXWW"
    return "\n".join("".join(chars[min(c // 25, 8)] for c in row) for row in counts)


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
        """Median hole fraction over FRAMES frames."""
        return float(np.median([hole_fraction(self.depth_image()) for _ in range(FRAMES)]))

    def cup_present(self, name="cup"):
        fraction = self.measure()
        found = is_cup(fraction)
        print(f"Camera: {name}: {fraction:.0%} of the middle has no reading -> "
              f"{'cup found' if found else 'NO cup'} (cup if at least {CUP_HOLE_FRACTION:.0%})")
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
    # and again with the spot empty. Set CUP_HOLE_FRACTION halfway between.
    camera = CupCamera().start()
    try:
        while True:
            input("Press Enter to measure (Ctrl+C to stop)")
            print(text_map(camera.depth_image()))
            f = camera.measure()
            print(f"Hole fraction in the middle: {f:.0%} -> {'cup' if is_cup(f) else 'no cup'} "
                  f"with CUP_HOLE_FRACTION = {CUP_HOLE_FRACTION:.0%}")
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
