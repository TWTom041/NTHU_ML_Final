"""Image-level leakage: the committed image lists, and the code that builds and checks them."""

from itertools import combinations

import pandas as pd
import pytest

from spatial_sam3.data import geosynth, splits


def test_committed_image_lists_are_pairwise_disjoint():
    lists = {name: splits.read_split(name) for name in ("eval", "dev", "synth_pool")}  # synth_pool = training images
    lists["custom"] = splits.custom_image_ids()
    lists["geosynth-dev"] = geosynth.image_ids("dev")
    lists["geosynth-test"] = geosynth.image_ids("test")
    assert all(lists.values())
    for a, b in combinations(lists, 2):
        assert not lists[a] & lists[b], f"{a} and {b} share images"


def test_committed_split_sizes_match_the_paper():
    assert {n: len(splits.read_split(n)) for n in ("eval", "dev", "synth_pool")} == {"eval": 6549, "dev": 2000, "synth_pool": 22407}


def frame(rows):
    return pd.DataFrame(rows, columns=["dataset", "split", "image_id"])


NO_REFL4 = pd.DataFrame({"coco_image_id": pd.array([], dtype="Int64")})


def test_image_evaluated_in_one_dataset_is_never_training_data_of_another(monkeypatch):
    monkeypatch.setattr(splits, "DEV_NUM_IMAGES", 2)
    df = frame([("refcocog", "train", i) for i in range(10)] + [("refcoco", "testA", 3), ("refcoco+", "val", 7)])
    built = splits.build_splits(df)
    assert built["eval"] == [3, 7]
    assert len(built["dev"]) == 2
    assert sorted(built["dev"] + built["synth_pool"]) == [0, 1, 2, 4, 5, 6, 8, 9]


@pytest.mark.parametrize("name", ["dev", "synth_pool"])
def test_leakage_check_rejects_an_evaluation_image_in_our_splits(name):
    image = min(splits.read_split(name))
    clean = frame([("refcoco", "val", min(splits.read_split("eval")))])
    splits.check_leakage(clean, NO_REFL4)
    with pytest.raises(AssertionError, match=name):
        splits.check_leakage(frame([("refcocog", "test", image)]), NO_REFL4)
    with pytest.raises(AssertionError, match=name):
        splits.check_leakage(clean, pd.DataFrame({"coco_image_id": pd.array([image], dtype="Int64")}))
