"""
Check with the RealSense depth camera whether a cup is where we expect it.

The robot moves the camera above a cup's spot and we look at the middle of the
depth image. A depth image holds a distance [m] for every pixel. If a cup is
there, the middle of the image sees the cup's rim or inside (closer); if not,
it sees the table (farther away).

    with CupCamera() as camera:
        if camera.cup_present():
            ... grab it ...

Set the two distances below by running this file with the camera above a cup
and above an empty spot:   python cup_camera.py
"""

import numpy as np

# The cup counts as present when the median distance in the middle of the image
# is shorter than this [m]. Pick a value between "above a cup" and "above the
# empty table" (python cup_camera.py prints both numbers).
CUP_MAX_DISTANCE = 0.25

ROI_FRACTION = 0.1     # look at the middle of the image: +-10% of its width and height
MIN_VALID = 0.2        # need readings for at least 20% of those pixels (0 = no reading)
WARMUP_FRAMES = 15     # skip the first frames while the camera's exposure settles
FRAMES_TO_AVERAGE = 5  # take the median over a few frames: less noise


def middle_distance(depth_m, roi=ROI_FRACTION, min_valid=MIN_VALID):
    """
    Median distance [m] in the middle of a depth image (2-D array, metres; 0 = no
    reading), or None if too few pixels have a reading.
    The median ignores a few wrong pixels, which an average would not.
    """
    h, w = depth_m.shape
    middle = depth_m[int(h * (0.5 - roi)):int(h * (0.5 + roi)),
                     int(w * (0.5 - roi)):int(w * (0.5 + roi))]
    valid = middle[middle > 0]
    if valid.size < min_valid * middle.size:
        return None
    return float(np.median(valid))


def is_cup(distance, max_distance=CUP_MAX_DISTANCE):
    """A cup is there if something is closer than max_distance in the middle of the view."""
    return distance is not None and distance < max_distance


class CupCamera:
    """The RealSense depth stream, opened once and kept open for the whole task."""

    def __init__(self, width=640, height=480, fps=30):
        self.size = (width, height, fps)
        self.pipeline = None
        self.scale = None

    def start(self):
        import pyrealsense2 as rs   # only needed when the camera is really used

        self.pipeline = rs.pipeline()
        config = rs.config()
        w, h, fps = self.size
        config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        profile = self.pipeline.start(config)
        # raw depth units -> metres (usually 0.001: the camera counts millimetres)
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        for _ in range(WARMUP_FRAMES):
            self.pipeline.wait_for_frames()
        return self

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def depth_image(self):
        """One depth image in metres (2-D numpy array; 0 = no reading)."""
        frames = self.pipeline.wait_for_frames()
        depth = frames.get_depth_frame()
        return np.asanyarray(depth.get_data()) * self.scale

    def measure(self):
        """Median distance [m] in the middle of the view over a few frames, or None."""
        readings = [middle_distance(self.depth_image()) for _ in range(FRAMES_TO_AVERAGE)]
        readings = [r for r in readings if r is not None]
        return float(np.median(readings)) if readings else None

    def cup_present(self, name="cup"):
        d = self.measure()
        found = is_cup(d)
        shown = "no reading" if d is None else f"{d:.3f} m"
        print(f"Camera: {name}: middle of the view at {shown} -> "
              f"{'cup found' if found else 'NO cup'} (cup if closer than {CUP_MAX_DISTANCE} m)")
        return found


def open_camera():
    """
    Start the camera, or return None (with a message) if it cannot be used:
    pyrealsense2 not installed or no camera plugged in. The task then skips the
    check and grabs every cup as before.
    """
    try:
        return CupCamera().start()
    except Exception as e:   # ImportError, or RuntimeError "No device connected"
        print(f"Camera not available ({e}); grabbing every cup without checking")
        return None


if __name__ == "__main__":
    # Calibration: hold the camera above a cup, then above an empty spot, and note both numbers.
    with CupCamera() as camera:
        print("Press Enter to measure, Ctrl+C to stop.")
        while True:
            input()
            d = camera.measure()
            print("no reading (too close, or a shiny/clear surface)" if d is None
                  else f"middle of the view: {d:.3f} m -> {'cup' if is_cup(d) else 'no cup'} "
                       f"with CUP_MAX_DISTANCE = {CUP_MAX_DISTANCE}")
