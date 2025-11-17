import tarfile
import pickle
from pathlib import Path

import numpy as np


class Cifar10Loader:
    def __init__(
        self,
        data_dir: str | Path,
        *,
        channels_last: bool = False,
        flatten: bool = False,
        normalize: bool = False,
        standardize: bool = False,
    ):
        """
        Cifar10Loader(data_dir, ...) will:

          - load CIFAR-10 from cifar-10-python.tar.gz
          - optionally apply:
              * normalization to [0, 1] (if normalize=True)
              * standardization using train-set per-channel mean/std (if standardize=True)
              * flattening to (N, 3072) (if flatten=True)
          - and then you can unpack the instance into:
              X_train, y_train, X_test, y_test

        Defaults:
          channels_last = False  -> (N, 3, 32, 32)
          flatten       = False
          normalize     = False
          standardize   = False

        Example:
          # raw uint8, channels-first:
          X_train, y_train, X_test, y_test = Cifar10Loader("data")

          # normalized to [0,1], flattened:
          X_train, y_train, X_test, y_test = Cifar10Loader(
              "data", channels_last=False, normalize=True, flatten=True
          )

          # standardized (z-score per channel, using train set stats):
          X_train, y_train, X_test, y_test = Cifar10Loader(
              "data", standardize=True
          )
        """
        self.data_dir = Path(data_dir)
        self.channels_last = channels_last
        self.flatten = flatten
        self.normalize = normalize
        self.standardize = standardize

        # For standardization stats
        self._standardize_stats_computed = False
        self.channel_mean_ = None
        self.channel_std_ = None

        # Load raw data
        X_train, y_train, X_test, y_test = self._load_cifar10_from_tar()

        # Decide if we need any preprocessing
        need_preprocess = bool(self.flatten or self.normalize or self.standardize)

        if need_preprocess:
            X_train = self._preprocess_images(X_train, is_train=True)
            X_test = self._preprocess_images(X_test, is_train=False)

        # Store as attributes
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test

    # This makes: X_train, y_train, X_test, y_test = Cifar10Loader(...)
    def __iter__(self):
        yield self.X_train
        yield self.y_train
        yield self.X_test
        yield self.y_test

    def _load_cifar10_from_tar(self):
        """
        Load CIFAR-10 from cifar-10-python.tar.gz inside self.data_dir.
        Returns X_train, y_train, X_test, y_test.
        """
        archive = self.data_dir / "cifar-10-python.tar.gz"
        base = "cifar-10-batches-py"

        def _load_batch(tf: tarfile.TarFile, member_name: str):
            with tf.extractfile(member_name) as f:
                d = pickle.load(f, encoding="latin1")
            X = d["data"]  # (10000, 3072) uint8
            y = np.array(d["labels"], dtype=np.int64)
            return X, y

        with tarfile.open(archive, "r:gz") as tf:
            # Train: concatenate data_batch_1...5
            X_tr_list, y_tr_list = [], []
            for i in range(1, 6):
                Xb, yb = _load_batch(tf, f"{base}/data_batch_{i}")
                X_tr_list.append(Xb)
                y_tr_list.append(yb)
            X_train = np.concatenate(X_tr_list, axis=0)  # (50000, 3072)
            y_train = np.concatenate(y_tr_list, axis=0)  # (50000, )

            # Test
            X_test, y_test = _load_batch(tf, f"{base}/test_batch")  # (10000, 3072)

        # Reshape to images: (N, 3, 32, 32)
        X_train = X_train.reshape(-1, 3, 32, 32)
        X_test = X_test.reshape(-1, 3, 32, 32)

        if self.channels_last:
            # (N, 32, 32, 3)
            X_train = np.transpose(X_train, (0, 2, 3, 1))
            X_test = np.transpose(X_test, (0, 2, 3, 1))

        return X_train, y_train, X_test, y_test

    def _preprocess_images(self, X: np.ndarray, *, is_train: bool) -> np.ndarray:
        """
        Preprocess CIFAR-10 images using the flags given in __init__.

        Order:
          1) cast to float32 if normalize or standardize
          2) normalize to [0, 1] if normalize=True
          3) standardize per channel (using train stats) if standardize=True
          4) flatten if flatten=True
        """
        X_proc = X

        # Step 1: cast to float32 if we will do any real-valued ops
        if self.normalize or self.standardize:
            if X_proc.dtype != np.float32:
                X_proc = X_proc.astype(np.float32, copy=False)

        # Step 2: normalization to [0,1]
        if self.normalize:
            X_proc /= 255.0

        # Step 3: standardization (z-score per channel, train-set stats)
        if self.standardize:
            if is_train and not self._standardize_stats_computed:
                # Compute per-channel mean/std on the training set
                if self.channels_last:
                    # (N, H, W, C) -> mean over N, H, W
                    axes = (0, 1, 2)
                else:
                    # (N, C, H, W) -> mean over N, H, W
                    axes = (0, 2, 3)

                mean = X_proc.mean(axis=axes, keepdims=True)
                std = X_proc.std(axis=axes, keepdims=True)

                # Protect against division by zero
                std[std < 1e-12] = 1.0

                self.channel_mean_ = mean
                self.channel_std_ = std
                self._standardize_stats_computed = True

            elif not self._standardize_stats_computed:
                raise RuntimeError(
                    "Standardization requested but training statistics "
                    "have not been computed yet."
                )

            X_proc = (X_proc - self.channel_mean_) / self.channel_std_

        # Step 4: flatten if requested
        if self.flatten:
            if X_proc.ndim == 4:
                # (N, C, H, W) or (N, H, W, C) -> (N, 3072)
                N = X_proc.shape[0]
                X_proc = X_proc.reshape(N, -1)
            elif X_proc.ndim == 3:
                # single image -> (1, 3072)
                X_proc = X_proc.reshape(1, -1)
            elif X_proc.ndim == 2:
                # already flattened
                pass
            else:
                raise ValueError("Expected 2D/3D/4D shape for CIFAR-10.")

        return X_proc
