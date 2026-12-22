import os

import joblib
import numpy as np
import torch

from datasets import augmentations
from datasets.datasets_utils import apply_observation_ratio, coco2h36m, crop_scale, random_move
from datasets.ntu2d_down import human_tracking, make_cam


class HUI360_2D_Dataset(torch.utils.data.Dataset):
    """
    HUI360 2D skeleton dataset (HUI or SSUP subset).

    PKL layout: ``{"config", "data", "labels", "ids"}`` with
    ``data`` of shape ``(N, T, 17, 3)`` (x, y, score in image pixels) and
    ``ids`` track identifiers matching lines in an optional ``track_list`` file.
  """

    SUBSET_FILES = {
        "hui": ("hui_train_data.pkl", "hui_test_dataset.pkl"),
        "ssup": ("ssup_train_dataset.pkl", "ssup_test_dataset.pkl"),
    }

    def __init__(
        self,
        subset,
        split,
        padding,
        data_root="./data/HUI360",
        pkl_path=None,
        l_ratio=None,
        input_size=48,
        mb_preprocess=True,
        mb_random_move=False,
        mb_scale_range=None,
        observe_ratio=1.0,
        partial_padding="repeat",
        partial_load=1.0,
        training=True,
        track_list=None,
    ):
        assert subset in self.SUBSET_FILES, f"subset must be one of {list(self.SUBSET_FILES)}"
        assert split in ["train", "val"]
        assert padding in ["confidence", "zero"]

        if l_ratio is None:
            l_ratio = [1.0]

        self.subset = subset
        self.split = split
        self.padding = padding
        self.data_root = data_root
        self.input_size = input_size
        self.mb_preprocess = mb_preprocess
        self.mb_random_move = mb_random_move
        self.mb_scale_range = mb_scale_range
        self.observe_ratio = observe_ratio
        self.partial_padding = partial_padding
        self.partial_load = partial_load
        self.l_ratio = l_ratio
        self.training = training
        # "none" (config default) or empty means keep all tracks
        if track_list is None or (isinstance(track_list, str) and track_list.strip().lower() in ("", "none")):
            self.track_list = None
        else:
            self.track_list = track_list

        if pkl_path is None:
            train_file, test_file = self.SUBSET_FILES[subset]
            pkl_path = os.path.join(data_root, train_file if split == "train" else test_file)

        self.pkl_path = pkl_path
        self.load_pkl(pkl_path=pkl_path, padding=padding)

        self.N, self.C, self.T, self.V, self.M = len(self.data), 3, input_size, 17, 1
        self.S = self.V
        self.B = self.V
        self.Bone = [
            (1, 2), (2, 4), (3, 5), (4, 6), (5, 7), (7, 9), (8, 10), (9, 11), (10, 8), (11, 9),
            (12, 14), (13, 15), (14, 16), (15, 17), (16, 14), (17, 15),
        ]

        if isinstance(observe_ratio, tuple):
            assert len(observe_ratio) == 2
            assert 0.01 <= observe_ratio[0] <= observe_ratio[1] <= 1.0
        elif isinstance(observe_ratio, float):
            assert 0.01 <= observe_ratio <= 1.0
        else:
            raise ValueError(f"Invalid observe_ratio: {observe_ratio}")

        print(len(self.data), len(self.number_of_frames))
        print("l_ratio", self.l_ratio)
        print(f"Observe Ratio = {self.observe_ratio} , l_ratio = {self.l_ratio}")

    def _estimate_img_shape(self, keypoint_xy):
        # height = float(np.max(keypoint_xy[..., 1]))
        # width = float(np.max(keypoint_xy[..., 0]))
        height = 1920
        width = 3840
        return (max(height, 1.0), max(width, 1.0))

    def _preprocess_sample(self, keypoint, padding):
        # keypoint: (T, V, 3) with pixel x/y and confidence score
        xy = keypoint[..., :2].astype(np.float32)
        conf = keypoint[..., 2:3].astype(np.float32)
        kp = xy[np.newaxis, ...]
        conf = conf[np.newaxis, ...]

        if self.mb_preprocess:
            img_shape = self._estimate_img_shape(kp)
            motion_cam = make_cam(x=kp, img_shape=img_shape)
            motion_cam = human_tracking(motion_cam)
            motion_cam = coco2h36m(motion_cam)
            motion = np.concatenate((motion_cam, conf), axis=-1)
            
            # no second view
            # if motion.shape[0] == 1:
            #     motion = np.concatenate((motion, np.zeros_like(motion)), axis=0)
            
            motion = motion.transpose([3, 1, 2, 0])
            return motion.astype(np.float32)

        height, width = self._estimate_img_shape(kp)
        kp_norm = kp.copy()
        kp_norm[..., 0] /= width
        kp_norm[..., 1] /= height
        if padding == "confidence":
            motion = np.concatenate([kp_norm, conf], axis=3)
        else:
            motion = np.concatenate([kp_norm, np.zeros_like(conf, dtype=np.float32)], axis=3)
        motion = motion.transpose([3, 1, 2, 0])
        if motion.shape[-1] == 1:
            motion = np.concatenate([motion, np.zeros_like(motion)], axis=3)
        return motion.astype(np.float32)

    def load_pkl(self, pkl_path, padding):
        # Load skeletons, labels, and track ids; keep only ids listed in track_list when set.
        def read_track_ids(path):
            # One track identifier per line; ignore blanks and # comments.
            ids = []
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        ids.append(line)
            return ids

        payload = joblib.load(pkl_path)
        raw_data = payload["data"]
        raw_labels = payload["labels"]
        raw_ids = payload["ids"] if "ids" in payload else None

        keep_ids = None
        if self.track_list:
            if not os.path.isfile(self.track_list):
                raise FileNotFoundError(f"track_list file does not exist: {self.track_list}")
            if raw_ids is None:
                raise KeyError(f"track_list={self.track_list} but pkl {pkl_path} has no 'ids' field")
            keep_ids = set(read_track_ids(self.track_list))

        self.data = []
        self.label = []
        self.ids = []
        self.number_of_frames = []
        n_total = len(raw_data)
        for i in range(n_total):
            track_id = str(raw_ids[i]) if raw_ids is not None else None
            if keep_ids is not None and track_id not in keep_ids:
                continue
            motion = self._preprocess_sample(raw_data[i], padding)
            self.data.append(motion)
            self.label.append(int(raw_labels[i]))
            self.ids.append(track_id)
            self.number_of_frames.append(motion.shape[1])

        if keep_ids is not None:
            found = set(self.ids)
            missing = sorted(keep_ids - found)
            print(
                f"Filtered tracks with {self.track_list}: kept {len(self.data)}/{n_total}, "
                f"missing {len(missing)} listed ids"
            )
            if missing:
                print(f"Missing track ids (not in pkl): {missing}")
            if len(self.data) == 0:
                raise ValueError(f"No tracks left after filtering with {self.track_list}")

        self.number_of_frames = np.array(self.number_of_frames)
        self.label = np.array(self.label, dtype=np.int32)

    def __len__(self):
        return int(self.N * self.partial_load)

    def get_joint_representation(self, data_numpy, timesteps):
        jt = data_numpy.transpose(1, 3, 2, 0)
        jt = jt.reshape(timesteps, self.M * self.V * self.C).astype("float32")
        js = data_numpy.transpose(3, 2, 1, 0)
        js = js.reshape(self.M * self.V, timesteps * self.C).astype("float32")
        return jt, js

    def get_bone_representation(self, data_numpy, timesteps):
        bone = np.zeros_like(data_numpy)
        for v1, v2 in self.Bone:
            bone[:, :, v1 - 1, :] = data_numpy[:, :, v1 - 1, :] - data_numpy[:, :, v2 - 1, :]
        bt = bone.transpose(1, 3, 2, 0)
        bt = bt.reshape(timesteps, self.M * self.V * self.C).astype("float32")
        bs = bone.transpose(3, 2, 1, 0)
        bs = bs.reshape(self.M * self.V, timesteps * self.C).astype("float32")
        return bt, bs

    def get_motion_representation(self, data_numpy, timesteps):
        motion = np.zeros_like(data_numpy)
        motion[:, :-1, :, :] = data_numpy[:, 1:, :, :] - data_numpy[:, :-1, :, :]
        mt = motion.transpose(1, 3, 2, 0)
        mt = mt.reshape(timesteps, self.M * self.V * self.C).astype("float32")
        ms = motion.transpose(3, 2, 1, 0)
        ms = ms.reshape(self.M * self.V, timesteps * self.C).astype("float32")
        return mt, ms

    def __getitem__(self, index):
        data_numpy = np.array(self.data[index])
        number_of_frames = self.number_of_frames[index]
        label = self.label[index]

        if isinstance(self.observe_ratio, tuple):
            if self.training:
                current_observe_ratio = np.random.uniform(
                    low=self.observe_ratio[0], high=self.observe_ratio[1]
                )
            else:
                observe_ratio_steps = np.linspace(self.observe_ratio[0], self.observe_ratio[1], 10)
                current_observe_ratio = observe_ratio_steps[index % len(observe_ratio_steps)]
        else:
            current_observe_ratio = self.observe_ratio

        data_numpy = augmentations.crop_subsequence(
            data_numpy, number_of_frames, self.l_ratio, self.input_size
        )

        if self.mb_preprocess and self.mb_random_move:
            data_numpy = data_numpy.transpose([3, 1, 2, 0])
            data_numpy = random_move(data_numpy)
            data_numpy = data_numpy.transpose([3, 1, 2, 0])

        data_numpy_org = data_numpy.copy()
        Torg = data_numpy_org.shape[1]
        Tpast = int(Torg * current_observe_ratio)

        data_numpy = apply_observation_ratio(
            data_numpy, current_observe_ratio, self.partial_padding
        )
        Tcut = data_numpy.shape[1]

        if self.mb_preprocess:
            data_numpy = data_numpy.transpose([3, 1, 2, 0])
            data_numpy_org = data_numpy_org.transpose([3, 1, 2, 0])
            if self.mb_scale_range and self.mb_scale_range != [0.0, 0.0]:
                # if scale range is [0.0, 0.0], do not apply scaling
                ratio = np.random.uniform(
                    low=self.mb_scale_range[0], high=self.mb_scale_range[1], size=1
                )[0]
                data_numpy = crop_scale(data_numpy, scale_range=self.mb_scale_range, force_ratio=ratio)
                data_numpy_org = crop_scale(
                    data_numpy_org, scale_range=self.mb_scale_range, force_ratio=ratio
                )
            data_numpy = data_numpy.transpose([3, 1, 2, 0])
            data_numpy_org = data_numpy_org.transpose([3, 1, 2, 0])

        self.T = Tcut
        jt, js = self.get_joint_representation(data_numpy, timesteps=Tcut)
        bt, bs = self.get_bone_representation(data_numpy, timesteps=Tcut)
        mt, ms = self.get_motion_representation(data_numpy, timesteps=Tcut)

        self.T = Torg
        jt_org, js_org = self.get_joint_representation(data_numpy_org, timesteps=Torg)
        bt_org, bs_org = self.get_bone_representation(data_numpy_org, timesteps=Torg)
        mt_org, ms_org = self.get_motion_representation(data_numpy_org, timesteps=Torg)

        replace_mask = np.zeros((self.input_size,), dtype=bool)
        replace_mask[:Tpast] = False
        replace_mask[Tpast:] = True
        replace_mask[-1] = True

        return (
            jt, js, bt, bs, mt, ms, data_numpy,
            jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_numpy_org,
            replace_mask, label,
        )
