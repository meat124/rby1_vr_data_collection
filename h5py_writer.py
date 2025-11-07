import h5py
import queue
from typing import Optional
import time
import threading
import numpy as np

class H5Writer:
    def __init__(self, path: str, flush_every: int = 60, flush_secs: float = 1.0):
        self.path = path
        self.flush_every = flush_every
        self.flush_secs = flush_secs
        self.q: "queue.Queue[Optional[dict]]" = queue.Queue(maxsize=1000)
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def start(self):
        print("H5 writer start\n")
        self.thread = threading.Thread(target=self._run, name="h5_writer", daemon=True)
        self.thread.start()
        return self

    def stop(self, join: bool = True):
        self.stop_event.set()
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        if join and self.thread:
            self.thread.join()

    def put(self, sample: dict, drop_oldest: bool = True):
        """
        Expected keys (any subset is fine):
          - ts: float (required)
          - robot_position: np.ndarray[float] (J,)
          - gripper_state: np.ndarray[float] (G,)
          - gripper_target: np.ndarray[float] (G,)
          - head_rgb: np.ndarray[uint8] shape (H, W, 3)
          - head_rgb_ts: float  # optional; defaults to ts
        """
        try:
            self.q.put_nowait(sample)
        except queue.Full:
            if drop_oldest:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.q.put_nowait(sample)
                except queue.Full:
                    pass
            else:
                self.q.put(sample)

    def _run(self):
        f = None
        # kinematics / gripper datasets
        d_time = d_robot = d_grip = d_grip_target = None
        idx = 0

        # camera datasets
        d_cam_time = d_cam_img = None
        cam_idx = 0

        last_flush = time.perf_counter()

        try:
            f = h5py.File(self.path, "w")
            grp = f.create_group("samples")
            # camera stored in a separate group
            cam_grp = f.create_group("head_rgb")
            batch = []

            while not self.stop_event.is_set():
                try:
                    item = self.q.get(timeout=0.2)
                except queue.Empty:
                    item = None

                if item is not None:
                    batch.append(item)

                # ----- Lazy dataset creation for kinematics/gripper -----
                if (d_time is None) and batch:
                    first = next((s for s in batch if s.get("robot_position") is not None), None)
                    rp_dim = len(first["robot_position"]) if first else 0

                    first_g = next((s for s in batch if s.get("gripper_state") is not None), None)
                    gs_dim = len(first_g["gripper_state"]) if first_g else 0

                    d_time = grp.create_dataset("time", shape=(0,), maxshape=(None,),
                                                dtype="f8", chunks=True, compression="gzip")
                    d_robot = (grp.create_dataset("robot_position",
                                                  shape=(0, rp_dim), maxshape=(None, rp_dim),
                                                  dtype="f8", chunks=True, compression="gzip")
                               if rp_dim > 0 else None)
                    d_grip = (grp.create_dataset("gripper_state",
                                                 shape=(0, gs_dim), maxshape=(None, gs_dim),
                                                 dtype="f8", chunks=True, compression="gzip")
                              if gs_dim > 0 else None)
                    d_grip_target = (grp.create_dataset("gripper_target",
                                                        shape=(0, gs_dim), maxshape=(None, gs_dim),
                                                        dtype="f8", chunks=True, compression="gzip")
                                     if gs_dim > 0 else None)

                # ----- Lazy dataset creation for camera -----
                if (d_cam_img is None) and batch:
                    cam_first = next((s for s in batch if s.get("head_rgb") is not None), None)
                    if cam_first is not None:
                        img = np.asarray(cam_first["head_rgb"])
                        if img.ndim != 3 or img.shape[2] not in (3, 4):
                            raise ValueError(f"head_rgb must be HxWx3(4) uint8, got {img.shape}")
                        H, W, C = img.shape
                        # timestamps for camera frames
                        d_cam_time = cam_grp.create_dataset(
                            "time", shape=(0,), maxshape=(None,), dtype="f8",
                            chunks=True, compression="gzip"
                        )
                        # frames (uint8), chunk on single frame for fast appends
                        d_cam_img = cam_grp.create_dataset(
                            "image", shape=(0, H, W, C), maxshape=(None, H, W, C),
                            dtype="u1", chunks=(1, H, W, C), compression="gzip"
                        )

                # ----- Append kinematics / gripper -----
                if batch and d_time is not None:
                    ts_list, rp_list, gs_list, gs_target_list = [], [], [], []

                    for s in batch:
                        ts_list.append(float(s["ts"]))
                        if d_robot is not None:
                            rp_list.append(
                                [np.nan] * d_robot.shape[1]
                                if s.get("robot_position") is None else s["robot_position"]
                            )
                        if d_grip is not None:
                            gs_list.append(
                                [np.nan] * d_grip.shape[1]
                                if s.get("gripper_state") is None else s["gripper_state"]
                            )
                        if d_grip_target is not None:
                            # if missing, fallback to gripper_state
                            if s.get("gripper_target") is None and s.get("gripper_state") is not None:
                                s["gripper_target"] = s["gripper_state"]
                            gs_target_list.append(
                                [np.nan] * d_grip_target.shape[1]
                                if s.get("gripper_target") is None else s["gripper_target"]
                            )

                    n_new = len(ts_list)
                    d_time.resize((idx + n_new,))
                    d_time[idx: idx + n_new] = np.asarray(ts_list, dtype=np.float64)

                    if d_robot is not None:
                        d_robot.resize((idx + n_new, d_robot.shape[1]))
                        d_robot[idx: idx + n_new, :] = np.asarray(rp_list, dtype=np.float64)

                    if d_grip is not None:
                        d_grip.resize((idx + n_new, d_grip.shape[1]))
                        d_grip[idx: idx + n_new, :] = np.asarray(gs_list, dtype=np.float64)

                    if d_grip_target is not None:
                        d_grip_target.resize((idx + n_new, d_grip_target.shape[1]))
                        d_grip_target[idx: idx + n_new, :] = np.asarray(gs_target_list, dtype=np.float64)

                    idx += n_new

                # ----- Append camera frames (independent index) -----
                if batch and (d_cam_img is not None):
                    cam_times, cam_imgs = [], []
                    for s in batch:
                        if s.get("head_rgb") is not None:
                            img = np.asarray(s["head_rgb"])
                            # (optional) validate shape matches dataset
                            if img.shape != d_cam_img.shape[1:]:
                                raise ValueError(
                                    f"head_rgb shape {img.shape} does not match dataset {d_cam_img.shape[1:]}"
                                )
                            cam_imgs.append(img.astype(np.uint8, copy=False))
                            cam_times.append(float(s.get("head_rgb_ts", s["ts"])))

                    if cam_times:
                        n_new_cam = len(cam_times)
                        d_cam_time.resize((cam_idx + n_new_cam,))
                        d_cam_time[cam_idx: cam_idx + n_new_cam] = np.asarray(cam_times, dtype=np.float64)

                        d_cam_img.resize((cam_idx + n_new_cam, *d_cam_img.shape[1:]))
                        d_cam_img[cam_idx: cam_idx + n_new_cam, ...] = np.stack(cam_imgs, axis=0)

                        cam_idx += n_new_cam

                # done with this batch
                if batch:
                    batch.clear()

                # flushing policy
                now = time.perf_counter()
                if ((idx % self.flush_every == 0 and idx > 0) or
                    (cam_idx % self.flush_every == 0 and cam_idx > 0) or
                    (now - last_flush > self.flush_secs)):
                    f.flush()
                    last_flush = now

                if item is None and self.stop_event.is_set() and self.q.empty():
                    break

        finally:
            if f is not None:
                f.flush()
                f.close()
