"""
MotionBERT H36M MPJPE (Protocol #1) — matches external/MotionBERT/train.py::evaluate.

Steps per clip:
  1. Zero root joint on normalized predictions if rootrel (training default).
  2. Denormalize (x, y, z) from [-1, 1] image space using camera resolution.
  3. Scale predictions by per-frame 2.5d_factor.
  4. Subtract root (joint 0) from pred and GT.
  5. mpjpe(...) — values are already in mm (no extra ×1000).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MB_ROOT = ROOT / "external" / "MotionBERT"
if str(MB_ROOT) not in sys.path:
    sys.path.insert(0, str(MB_ROOT))
if str(MB_ROOT / "lib" / "model") not in sys.path:
    sys.path.insert(0, str(MB_ROOT / "lib" / "model"))

from loss import mpjpe as mpjpe_numpy  # noqa: E402


def _train_hw(reader) -> np.ndarray:
    """Per-frame (res_w, res_h) for train split, same logic as DataReaderH36M.read_hw."""
    hw = np.zeros((len(reader.dt_dataset["train"]["camera_name"]), 2), dtype=np.float32)
    for idx, camera_name in enumerate(reader.dt_dataset["train"]["camera_name"]):
        if camera_name in ("54138969", "60457274"):
            hw[idx] = (1000, 1002)
        elif camera_name in ("55011271", "58860488"):
            hw[idx] = (1000, 1000)
        else:
            raise ValueError(f"Unknown camera {camera_name} at train index {idx}")
    return hw


class H36MMotionBERTEval:
    """Clip-indexed metadata for MotionBERT-compatible MPJPE in mm."""

    def __init__(
        self,
        dt_root: str,
        dt_file: str,
        split: str,
        clip_len: int,
        *,
        rootrel: bool = True,
    ) -> None:
        from lib.data.datareader_h36m import DataReaderH36M  # noqa: WPS433

        self.rootrel = bool(rootrel)
        self.split = split
        self.reader = DataReaderH36M(
            n_frames=int(clip_len),
            sample_stride=1,
            data_stride_train=81,
            data_stride_test=int(clip_len),
            dt_root=dt_root,
            dt_file=dt_file,
        )
        split_id_train, split_id_test = self.reader.get_split_id()
        self.split_ids = split_id_train if split == "train" else split_id_test

        ds = self.reader.dt_dataset[split]
        self.gt_2p5d = np.asarray(ds["joints_2.5d_image"], dtype=np.float32)
        self.factors = np.asarray(ds["2.5d_factor"], dtype=np.float32)

        if split == "test":
            self.hw = self.reader.get_hw()
        else:
            train_hw = _train_hw(self.reader)
            self.hw = train_hw[self.split_ids][:, 0, :]

    @staticmethod
    def clip_index_from_path(path: str) -> int:
        return int(Path(path).stem)

    @staticmethod
    def denormalize_poses(tj3: np.ndarray, res_w: float, res_h: float) -> np.ndarray:
        out = np.asarray(tj3, dtype=np.float64).copy()
        out[:, :, :2] = (out[:, :, :2] + np.array([1.0, res_h / res_w], dtype=np.float64)) * res_w / 2.0
        out[:, :, 2:] = out[:, :, 2:] * res_w / 2.0
        return out.astype(np.float32)

    def _factor_t11(self, clip_idx: int) -> np.ndarray:
        frame_ids = self.split_ids[clip_idx]
        f = self.factors[frame_ids]
        return f[:, None, None].astype(np.float32)

    def norm_to_rootrel_mm(
        self, pred_norm: np.ndarray, clip_idx: int, *, zero_root: bool | None = None
    ) -> np.ndarray:
        """Normalized pose -> root-relative mm (MotionBERT test protocol).

        ``zero_root`` forces the normalized root joint to (0, 0, 0) *before*
        denormalizing, mirroring ``train.py::evaluate``. This is only valid for
        poses produced by a model trained with rootrel supervision (root target
        zeroed in normalized space, e.g. the oracle DSTFormer/lift head and
        anything derived from it). Poses sourced from the raw H36M ``data_label``
        / ``joint3d_image`` field (e.g. GT history fed to / predicted by the
        ``gt_simple`` siMLPe model) carry a real, non-zero root position — zeroing
        it introduces a spurious constant offset. Defaults to ``self.rootrel`` when
        not given.
        """
        pred = np.asarray(pred_norm, dtype=np.float32).copy()
        if self.rootrel if zero_root is None else zero_root:
            pred[:, 0, :] = 0.0
        res_w, res_h = self.hw[clip_idx]
        pred = self.denormalize_poses(pred, float(res_w), float(res_h))
        pred = pred * self._factor_t11(clip_idx)
        return pred - pred[:, 0:1, :]

    def gt_rootrel_mm(self, clip_idx: int) -> np.ndarray:
        gt = self.gt_2p5d[self.split_ids[clip_idx]].astype(np.float32).copy()
        return gt - gt[:, 0:1, :]

    def mpjpe_frames_mm(
        self,
        pred_norm: np.ndarray,
        clip_idx: int,
        *,
        ref: str,
        ref_norm: np.ndarray | None = None,
        pred_zero_root: bool | None = None,
        ref_zero_root: bool | None = None,
    ) -> np.ndarray:
        """Per-frame MPJPE (mm), shape (T,)."""
        pred_mm = self.norm_to_rootrel_mm(pred_norm, clip_idx, zero_root=pred_zero_root)
        if ref == "gt":
            gt_mm = self.gt_rootrel_mm(clip_idx)
        elif ref == "oracle":
            if ref_norm is None:
                raise ValueError("ref_norm required when ref='oracle'")
            gt_mm = self.norm_to_rootrel_mm(ref_norm, clip_idx, zero_root=ref_zero_root)
        else:
            raise ValueError(f"Unknown ref {ref!r}")
        assert pred_mm.shape == gt_mm.shape
        return mpjpe_numpy(pred_mm, gt_mm)

    def _frame_ids(self, clip_idx: int) -> np.ndarray:
        return self.split_ids[clip_idx]

    def frame_norm_to_rootrel_mm(
        self,
        pose_j3: np.ndarray,
        clip_idx: int,
        frame: int,
        *,
        zero_root: bool | None = None,
    ) -> np.ndarray:
        """Single frame (J, 3) in normalized space -> root-relative mm.

        See ``norm_to_rootrel_mm`` for the meaning of ``zero_root``.
        """
        pose = np.asarray(pose_j3, dtype=np.float32).reshape(1, -1, 3).copy()
        if self.rootrel if zero_root is None else zero_root:
            pose[:, 0, :] = 0.0
        res_w, res_h = self.hw[clip_idx]
        pose = self.denormalize_poses(pose, float(res_w), float(res_h))
        factor = float(self.factors[self._frame_ids(clip_idx)[frame]])
        pose = pose * factor
        pose = pose - pose[:, 0:1, :]
        return pose[0]

    def mpjpe_pose_mm(
        self,
        pred_j3: np.ndarray,
        clip_idx: int,
        frame: int,
        *,
        ref_key: str,
        ref_j3: np.ndarray | None = None,
        pred_zero_root: bool | None = None,
        ref_zero_root: bool | None = None,
    ) -> float:
        """MPJPE (mm) between two single-frame poses (J, 3) in normalized space.

        ``pred_zero_root`` / ``ref_zero_root`` override ``self.rootrel`` for this
        call. Pass ``False`` for poses sourced from the raw ``data_label`` /
        ``joint3d_image`` field (real, non-zero root position) rather than a
        rootrel-trained model's output — see ``norm_to_rootrel_mm``.
        """
        pred_mm = self.frame_norm_to_rootrel_mm(pred_j3, clip_idx, frame, zero_root=pred_zero_root)
        if ref_key == "gt_3d":
            if ref_j3 is not None:
                ref_mm = self.frame_norm_to_rootrel_mm(ref_j3, clip_idx, frame, zero_root=ref_zero_root)
            else:
                ref_mm = self.gt_rootrel_mm(clip_idx)[frame]
        elif ref_key == "oracle_3d":
            if ref_j3 is None:
                raise ValueError("ref_j3 required for oracle_3d reference")
            ref_mm = self.frame_norm_to_rootrel_mm(ref_j3, clip_idx, frame, zero_root=ref_zero_root)
        else:
            raise ValueError(f"Unknown ref_key {ref_key!r}")
        return float(mpjpe_numpy(pred_mm[None], ref_mm[None])[0])

    def mpjpe_frame_mm(
        self,
        pred_norm: np.ndarray,
        clip_idx: int,
        frame: int,
        *,
        ref: str,
        ref_norm: np.ndarray | None = None,
        pred_zero_root: bool | None = None,
        ref_zero_root: bool | None = None,
    ) -> float:
        return float(
            self.mpjpe_frames_mm(
                pred_norm,
                clip_idx,
                ref=ref,
                ref_norm=ref_norm,
                pred_zero_root=pred_zero_root,
                ref_zero_root=ref_zero_root,
            )[frame]
        )

    def mpjpe_mean_mm(
        self,
        pred_norm: np.ndarray,
        clip_idx: int,
        *,
        ref: str,
        ref_norm: np.ndarray | None = None,
        pred_zero_root: bool | None = None,
        ref_zero_root: bool | None = None,
    ) -> float:
        return float(
            self.mpjpe_frames_mm(
                pred_norm,
                clip_idx,
                ref=ref,
                ref_norm=ref_norm,
                pred_zero_root=pred_zero_root,
                ref_zero_root=ref_zero_root,
            ).mean()
        )

    def per_joint_mpjpe_mm(
        self,
        pred_norm: np.ndarray,
        clip_idx: int,
        frame: int,
        *,
        ref_key: str,
        ref_norm: np.ndarray | None = None,
        pred_zero_root: bool | None = None,
        ref_zero_root: bool | None = None,
    ) -> np.ndarray:
        """Per-joint MPJPE (mm) at one frame, shape (J,)."""
        pred_mm = self.frame_norm_to_rootrel_mm(pred_norm, clip_idx, frame, zero_root=pred_zero_root)
        if ref_key == "gt_3d":
            if ref_norm is not None:
                ref_mm = self.frame_norm_to_rootrel_mm(ref_norm, clip_idx, frame, zero_root=ref_zero_root)
            else:
                ref_mm = self.gt_rootrel_mm(clip_idx)[frame]
        elif ref_key == "oracle_3d":
            if ref_norm is None:
                raise ValueError("ref_norm required for oracle_3d reference")
            ref_mm = self.frame_norm_to_rootrel_mm(ref_norm, clip_idx, frame, zero_root=ref_zero_root)
        else:
            raise ValueError(f"Unknown ref_key {ref_key!r}")
        return np.linalg.norm(pred_mm - ref_mm, axis=-1).astype(np.float32)


def load_motionbert_eval_for_viz(
    dt_root: str,
    dt_file: str,
    split: str,
    clip_len: int,
    *,
    rootrel: bool = True,
) -> H36MMotionBERTEval:
    pkl_path = Path(dt_root) / dt_file
    if not pkl_path.is_file():
        raise FileNotFoundError(
            f"MotionBERT source pkl not found at {pkl_path} "
            "(required for --joint_mpjpe mm conversion)"
        )
    return H36MMotionBERTEval(
        dt_root=dt_root,
        dt_file=dt_file,
        split=split,
        clip_len=clip_len,
        rootrel=rootrel,
    )


def try_load_motionbert_eval(cfg: dict, input_size: int, split: str) -> H36MMotionBERTEval | None:
    mb = cfg.get("motionbert_eval") or {}
    if mb.get("enabled", True) is False:
        return None
    dt_root = mb.get("dt_root", "./data/motion3d")
    dt_file = mb.get("dt_file", "h36m_sh_conf_cam_source_final.pkl")
    pkl_path = Path(dt_root) / dt_file
    if not pkl_path.is_file():
        raise FileNotFoundError(f"MotionBERT source pkl not found at {pkl_path}")
    rootrel = mb.get("rootrel", True)
    print(f"MotionBERT MPJPE eval: {pkl_path} | split={split} | rootrel={rootrel}")
    return H36MMotionBERTEval(
        dt_root=dt_root,
        dt_file=dt_file,
        split=split,
        clip_len=input_size,
        rootrel=rootrel,
    )
