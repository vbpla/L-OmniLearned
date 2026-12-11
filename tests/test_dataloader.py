import h5py
import numpy as np
import pytest
import torch

from lomnilearned.dataloader import (
    HEPDataset,
    StreamingHEPDataset,
    collate_point_cloud,
    load_data,
)

NUM_PARTICLES, NUM_FEATURES = 12, 9


def write_files(directory, sizes, label_offset=2, seed=0, fourmomenta=True):
    # jet j of the whole set carries its id in feature 1 of its first particle;
    # 'fourmomenta' carries it in E of its first particle
    rng = np.random.default_rng(seed)
    paths, jet_id = [], 0
    for i, n in enumerate(sizes):
        data = rng.normal(size=(n, NUM_PARTICLES, NUM_FEATURES)).astype(np.float32)
        data[:, -3:, :] = 0  # zero padding
        data[:, :, 2] = np.where(data[:, :, 2] == 0, 0, np.abs(data[:, :, 2]) + 0.1)
        data[:, :, 4] = rng.integers(0, 5, size=(n, NUM_PARTICLES))  # pid column
        data[:, 0, 1] = np.arange(jet_id, jet_id + n)
        jet_id += n
        path = directory / f"file_{i}.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("data", data=data)
            f.create_dataset("pid", data=np.full(n, label_offset + i % 3))
            f.create_dataset("global", data=rng.normal(size=(n, 3)).astype(np.float32))
            if fourmomenta:
                p4 = rng.normal(size=(n, NUM_PARTICLES, 4)).astype(np.float32)
                p4[:, :, 0] = np.abs(p4[:, :, 0]) + 1
                p4[:, 0, 0] = data[:, 0, 1] + 1000
                p4[:, -3:, :] = 0
                f.create_dataset("fourmomenta", data=p4)
        paths.append(str(path))
    return paths, jet_id


def jet_ids(batch):
    return batch["X"][:, 0, 1].round().long().tolist()


def iterate(dataset, worker, num_workers, monkeypatch):
    class Info:
        id = worker

    Info.num_workers = num_workers
    monkeypatch.setattr("lomnilearned.dataloader.get_worker_info", lambda: Info)
    return list(iter(dataset))


@pytest.mark.parametrize("clip_inputs", [False, True])
def test_stream_matches_jet_by_jet_loader(tmp_path, clip_inputs):
    paths, total = write_files(tmp_path, [23, 17, 30])
    options = dict(
        use_cond=True, use_pid=True, pid_idx=4, use_add=True, num_add=4,
        label_shift=2, clip_inputs=clip_inputs,
    )
    indices = [(f, i) for f, n in enumerate([23, 17, 30]) for i in range(n)]
    reference = collate_point_cloud(
        [HEPDataset(paths, indices, **options)[i] for i in range(total)]
    )
    stream = StreamingHEPDataset(
        paths, batch=8, shuffle=False, fetch_step=0.2, min_read=1, **options
    )
    batches = list(iter(stream))
    assert len(batches) == len(stream) == -(-total // 8)
    # files are interleaved, so match jets by their (unique) conditions
    order = torch.argsort(torch.cat([b["cond"][:, 0] for b in batches]))
    ref_order = torch.argsort(reference["cond"][:, 0])
    for key in ["X", "y", "cond", "pid", "add_info", "fourmomenta"]:
        got = torch.cat([b[key] for b in batches])[order]
        assert got.dtype == reference[key].dtype and got.shape == reference[key].shape
        assert torch.equal(got, reference[key][ref_order]), key
    assert batches[0]["X"].shape[1] == NUM_PARTICLES  # padding kept


def test_stream_covers_every_jet_once_per_pass(tmp_path, monkeypatch):
    sizes = [41, 13, 29, 7]
    paths, total = write_files(tmp_path, sizes)
    num_ranks, num_workers = 2, 3
    passes = []
    for _ in range(2):
        seen = []
        for rank in range(num_ranks):
            dataset = StreamingHEPDataset(
                paths, batch=4, rank=rank, size=num_ranks, num_workers=num_workers,
                fetch_step=0.3, min_read=1,
            )
            batches = []
            for worker in range(num_workers):
                batches += iterate(dataset, worker, num_workers, monkeypatch)
            assert len(batches) == len(dataset)
            seen += [i for b in batches for i in jet_ids(b)]
        assert sorted(seen) == list(range(total))
        passes.append(seen)
    assert passes[0] != passes[1]  # reshuffled every pass


def test_stream_fetches_are_class_balanced(tmp_path):
    paths, _ = write_files(tmp_path, [300, 300, 300])
    dataset = StreamingHEPDataset(paths, batch=90, fetch_step=0.1, min_read=1, label_shift=2)
    for b in iter(dataset):
        assert torch.bincount(b["y"], minlength=3).tolist() == [30, 30, 30]


def test_stream_min_read(tmp_path):
    paths, _ = write_files(tmp_path, [300, 300])
    dataset = StreamingHEPDataset(paths, batch=10, fetch_step=0.01, min_read=50)
    fetches = [dataset._jet_range(r) for r in dataset._load_ranges(0, 1, rng=None)]
    sizes = np.array([stop - start for start, stop in fetches])
    assert len(fetches) == 6
    assert (abs(sizes - 50) <= 1).all() and (sizes.sum(0) == 300).all()


def test_load_data_stream_with_workers(tmp_path):
    split = tmp_path / "jetclass" / "train"
    split.mkdir(parents=True)
    _, total = write_files(split, [50, 35])
    loader = load_data(
        "jetclass", str(tmp_path), batch=16, dataset_type="train", use_pid=True, use_add=True,
        num_workers=2, stream=True, fetch_step=0.2,
    )
    batches = list(loader)
    assert len(batches) == len(loader)
    assert sorted(i for b in batches for i in jet_ids(b)) == list(range(total))
    assert set(torch.cat([b["y"] for b in batches]).tolist()) <= {0, 1, 2}
    assert not (split / "file_index.npy").exists()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["classifier", "pretrain", "generator"])
def test_fourmomenta_always_loaded_with_their_jets(tmp_path, stream, mode):
    split = tmp_path / "jetclass" / "train"
    split.mkdir(parents=True)
    _, total = write_files(split, [50, 35])
    loader = load_data(
        "jetclass", str(tmp_path), batch=16, dataset_type="train", num_workers=0,
        stream=stream, fetch_step=0.2, mode=mode,
    )
    batches = list(loader)
    for b in batches:
        assert b["fourmomenta"].shape == b["X"].shape[:2] + (4,)
        # shuffled, but each jet keeps its own four-momenta and padding
        assert torch.equal(b["fourmomenta"][:, 0, 0] - 1000, b["X"][:, 0, 1])
        assert torch.equal(b["fourmomenta"][..., 0] > 0, b["X"][..., 2] != 0)
    seen = sorted(i for b in batches for i in jet_ids(b))
    assert seen == list(range(total))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["classifier", "generator"])
def test_files_without_fourmomenta_are_rejected(tmp_path, stream, mode):
    split = tmp_path / "jetclass" / "train"
    split.mkdir(parents=True)
    write_files(split, [20], fourmomenta=False)
    with pytest.raises(KeyError, match="fourmomenta"):
        loader = load_data(
            "jetclass", str(tmp_path), batch=8, dataset_type="train", num_workers=0,
            stream=stream, mode=mode,
        )
        next(iter(loader))
