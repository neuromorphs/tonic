import numpy as np

from tonic.slicers import (
    SliceAtIndices,
    SliceAtTimePoints,
    SliceByEventCount,
    SliceByTime,
    SliceByTimeBins,
    slice_events_at_indices,
)


def test_slice_at_indices_class():
    slicer = SliceAtIndices(start_indices=[0, 3, 5], end_indices=[3, 5, 7])
    data = np.arange(7)

    slices, _ = slicer.slice(data, None)
    assert len(slices) == 3


def test_slice_at_indices_method():
    data = np.arange(7)
    slices = slice_events_at_indices(
        data, start_indices=[0, 3, 5], end_indices=[3, 5, 7]
    )

    assert len(slices) == 3


def test_slice_at_time_points_class():
    data = np.arange(100).astype(dtype=[("t", float)])
    slicer = SliceAtTimePoints(start_tw=[10, 20, 50], end_tw=[20, 50, 100])

    slices, _ = slicer.slice(data=data, targets=None)

    assert len(slices) == 3


def test_slice_by_event_count():
    data = np.arange(100)
    slicer = SliceByEventCount(event_count=50, overlap=25, include_incomplete=False)

    data_slice, _ = slicer.slice(data, None)

    assert len(data_slice) == 3


def test_slice_by_time():
    data = np.arange(101).astype(dtype=[("t", float)])
    slicer = SliceByTime(time_window=5)

    slices, _ = slicer.slice(data, None)

    assert len(slices) == 20


def test_slice_by_time_bins_small_and_boundary_inputs():
    # Single event
    single = np.array([(100,)], dtype=[("t", int)])
    slices, _ = SliceByTimeBins(bin_count=1).slice(single, None)
    assert len(slices) == 1
    assert len(slices[0]) == 1

    # Identical timestamps across multiple bins
    same_ts = np.array([(100,), (100,)], dtype=[("t", int)])
    slices, _ = SliceByTimeBins(bin_count=3).slice(same_ts, None)
    assert [len(s) for s in slices] == [2, 0, 0]

    # Small duration (< bin_count) and exact right endpoint inclusion
    short = np.array([(0,), (1,), (2,)], dtype=[("t", int)])
    slices, _ = SliceByTimeBins(bin_count=5).slice(short, None)
    assert len(slices) == 5
    assert sum(len(s) for s in slices) == 3
    assert slices[0]["t"].tolist() == [0]
    assert slices[-1]["t"].tolist() == [2]

    # Empty input
    empty = np.array([], dtype=[("t", int)])
    slices, _ = SliceByTimeBins(bin_count=2).slice(empty, None)
    assert [len(s) for s in slices] == [0, 0]
