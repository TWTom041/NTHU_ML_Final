"""Training losses on tiny tensors, and the word swap used by the prompt-sensitivity probe."""

import math

import pytest
import torch

from spatial_sam3.training import exhaustive_loss, referring_loss, swap_direction

# One prompt, four queries: queries 0-2 sit on three instances of the category, query 3 on background.
# The expression names instance 0.
REFERENT = torch.tensor([[0.9, 0.0, 0.0, 0.0]])
ALL_INSTANCES = [torch.tensor([[0.9, 0.0, 0.0, 0.0], [0.0, 0.9, 0.0, 0.0], [0.0, 0.0, 0.9, 0.0]])]
ANSWER_ONE = torch.tensor([[5.0, -5.0, -5.0, -5.0]])
ANSWER_ALL = torch.tensor([[5.0, 5.0, 5.0, -5.0]])


def test_referring_objective_prefers_the_one_named_instance():
    assert referring_loss(ANSWER_ONE, REFERENT, "multi") < referring_loss(ANSWER_ALL, REFERENT, "multi")


def test_exhaustive_objective_prefers_every_instance():
    assert exhaustive_loss(ANSWER_ALL, ALL_INSTANCES) < exhaustive_loss(ANSWER_ONE, ALL_INSTANCES)


def test_the_targets_not_the_focal_loss_decide_the_preference():
    referent_only = [REFERENT]
    assert exhaustive_loss(ANSWER_ONE, referent_only) < exhaustive_loss(ANSWER_ALL, referent_only)


def test_gradients_on_the_other_instances_have_opposite_signs():
    z = torch.zeros(1, 4, requires_grad=True)
    referring, = torch.autograd.grad(referring_loss(z, REFERENT, "multi"), z)
    exhaustive, = torch.autograd.grad(exhaustive_loss(z, ALL_INSTANCES), z)
    assert referring[0, 0] < 0 and exhaustive[0, 0] < 0  # both raise the referent
    assert (referring[0, 1:3] > 0).all()  # pushed down
    assert (exhaustive[0, 1:3] < 0).all()  # pulled up


def test_referring_loss_values():
    z = torch.zeros(1, 4)
    assert float(referring_loss(z, REFERENT, "multi")) == pytest.approx(math.log(4))
    duplicates = torch.tensor([[0.9, 0.8, 0.0, 0.0]])  # two queries on the referent
    assert float(referring_loss(z, duplicates, "multi")) == pytest.approx(math.log(2))


def test_duplicate_queries_of_the_referent_do_not_compete():
    both = torch.tensor([[8.0, 8.0, -8.0, -8.0]])
    ious = torch.tensor([[0.9, 0.8, 0.0, 0.0]])
    assert float(referring_loss(both, ious, "multi")) == pytest.approx(0.0, abs=1e-4)
    assert float(referring_loss(both, ious, "single")) == pytest.approx(math.log(2), abs=1e-4)


def test_prompts_without_a_matching_query_are_skipped():
    nothing = torch.tensor([[0.1, 0.0, 0.0, 0.0]])
    assert referring_loss(ANSWER_ONE, nothing, "multi") is None
    assert exhaustive_loss(ANSWER_ONE, [nothing]) is None
    logits, ious = torch.cat([ANSWER_ALL, ANSWER_ONE]), torch.cat([REFERENT, nothing])
    torch.testing.assert_close(referring_loss(logits, ious, "multi"), referring_loss(ANSWER_ALL, REFERENT, "multi"))
    torch.testing.assert_close(exhaustive_loss(logits, [ALL_INSTANCES[0], nothing]), exhaustive_loss(ANSWER_ALL, ALL_INSTANCES))


@pytest.mark.parametrize(
    ("sentence", "swapped"),
    [
        ("the tree on the left", "the tree on the right"),
        ("Top RIGHT window", "bottom left window"),
        ("leftmost cup", "rightmost cup"),
        ("lower bunk", "upper bunk"),
        ("laptop on the left", "laptop on the right"),  # "top" inside a word stays
    ],
)
def test_swap_direction(sentence, swapped):
    assert swap_direction(sentence) == swapped
    assert swap_direction(swapped) == sentence.lower()


@pytest.mark.parametrize("sentence", ["red cup", "the cup next to the laptop", "woman in a tank top"])
def test_nothing_to_swap(sentence):
    assert swap_direction(sentence) is None


@pytest.mark.xfail(strict=True, reason="known bug: only 'tank top' is protected, not the lexicon's other clothing phrases")
@pytest.mark.parametrize("clothing", ["top hat", "tube top", "crop top"])
def test_swap_leaves_clothing_alone(clothing):
    assert swap_direction(f"man in {clothing} on the left") == f"man in {clothing} on the right"
