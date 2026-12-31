"""Read tensor-only archives in original task, support and query order."""
import numpy as np
import torch
from torch_geometric.data import Data


def load_tasks(source):
    """Restore the original per-task [support, query] lists without unpickling."""
    with np.load(source, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    ids, sizes = data.pop("tasks"), data.pop("sizes")
    if len(set(ids)) != len(ids) or sizes.shape != (len(ids), 2):
        raise ValueError("Invalid task index")
    if sizes.sum() != len(data["y"]) or np.any(sizes < 0):
        raise ValueError("Invalid sample counts")

    def sample(i):
        fields = {}
        for key, values in data.items():
            if key.endswith("_ptr"):
                continue
            offsets = data.get(key + "_ptr")
            if offsets is None:
                array = values[i]
            else:
                start, end = offsets[i:i+2]
                array = values[:, start:end] if key == "edge_index" else values[start:end]
            fields[key] = torch.from_numpy(array)
        return Data(**fields)

    tasks = {}
    i = 0
    for task, (n_support, n_query) in zip(ids, sizes):
        middle = i + n_support
        end = middle + n_query
        tasks[str(task)] = [[sample(j) for j in range(i, middle)],
                            [sample(j) for j in range(middle, end)]]
        i = end
    return tasks
