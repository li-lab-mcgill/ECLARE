import importlib
from functools import partial
import numpy as np
import torch
from scipy.sparse import issparse

# Import the original annloader module
original_annloader = importlib.import_module("anndata.experimental.pytorch._annloader")

# Import everything from original _annloader.py
globals().update({name: getattr(original_annloader, name) for name in dir(original_annloader) if not name.startswith("__")})


class CustomBatchIndexSampler(original_annloader.BatchIndexSampler):
    """Custom version of BatchIndexSampler that supports explicit indices."""

    def __init__(self, n_obs, batch_size, indices=None, shuffle=False, drop_last=False):
        super().__init__(n_obs, batch_size, shuffle, drop_last)
        self.indices = indices if indices is not None else None

    def __iter__(self):
        indices = self.indices if self.indices is not None else (
            np.random.permutation(self.n_obs).tolist() if self.shuffle else list(range(self.n_obs))
        )
        for i in range(0, self.n_obs, self.batch_size):
            batch = indices[i: min(i + self.batch_size, self.n_obs)]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            yield batch


def gpu_densify_converter(arr, use_cuda, pin_memory):
    """
    Like anndata's default_converter, but sparse arrays are moved to the GPU before being densified, as float32.
    Densifying on the CPU dominates batch time for wide data (e.g. ~650 ms for 800 nuclei x 100k peaks, vs a few ms on the GPU).
    """
    if use_cuda and issparse(arr) and np.issubdtype(arr.dtype, np.number):
        arr = arr.tocsr()
        return torch.sparse_csr_tensor(
            torch.from_numpy(arr.indptr).long(), torch.from_numpy(arr.indices).long(), torch.from_numpy(arr.data).float(),
            size=arr.shape, device='cuda').to_dense()
    return original_annloader.default_converter(arr, use_cuda, pin_memory)


class CustomAnnLoader(original_annloader.AnnLoader):
    """Custom AnnLoader that allows specifying explicit indices, and densifies sparse batches on the GPU."""

    def __init__(self, *args, indices=None, **kwargs):
        self.indices = indices

        # Check if indices are provided
        if indices is not None:
            batch_size = kwargs.get("batch_size", 1)
            shuffle = kwargs.get("shuffle", False)
            drop_last = kwargs.get("drop_last", False)

            # Use custom sampler before calling super().__init__()
            kwargs["sampler"] = CustomBatchIndexSampler(
                len(args[0]), batch_size=batch_size, indices=indices, shuffle=shuffle, drop_last=drop_last
            )
            kwargs["batch_size"] = None  # Ensures batch_size is handled by sampler

        # Use own converter instead of anndata's default converter
        use_default_converter = kwargs.pop("use_default_converter", True)
        use_cuda = kwargs.get("use_cuda", False)
        pin_memory = kwargs.pop("pin_memory", False) if use_default_converter else False

        # Now call the parent class constructor with updated kwargs
        super().__init__(*args, use_default_converter=False, **kwargs)

        if use_default_converter:
            converter = partial(gpu_densify_converter, use_cuda=use_cuda, pin_memory=pin_memory)
            self.dataset.convert = original_annloader._convert_on_top(self.dataset.convert, converter, dict(self.dataset.attrs_keys, X=[]))



# Override specific functions/classes
globals().update({
    "BatchIndexSampler": CustomBatchIndexSampler,
    "AnnLoader": CustomAnnLoader,
})


def get_custom_ann_loader(*args, **kwargs):
    """Wrapper function to instantiate the CustomAnnLoader."""
    return CustomAnnLoader(*args, **kwargs)
