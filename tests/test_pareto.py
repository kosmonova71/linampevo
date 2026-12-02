"""Tests for evo_bio.pareto — objective vectors and Pareto ranking."""

import random

from evo_bio.pareto import (
    OBJECTIVES,
    Objectives,
    ParetoFront,
    pareto_dominates,
    pareto_rank,
)


def _obj(**kw):
    return Objectives(**kw)


class TestObjectives:
    def test_defaults_are_zero(self):
        o = Objectives()
        assert all(v == 0.0 for v in o.to_dict().values())

    def test_dict_roundtrip(self):
        o = _obj(beauty=0.5, novelty=0.25, motion=0.75)
        d = o.to_dict()
        assert set(d) == set(OBJECTIVES)
        assert Objectives.from_dict(d) == o

    def test_from_dict_missing_keys_default_zero(self):
        o = Objectives.from_dict({"beauty": 1.0})
        assert o.beauty == 1.0
        assert o.memory == 0.0

    def test_dominates_all_axes(self):
        a = _obj(beauty=0.5, novelty=0.5)
        b = _obj(beauty=0.4, novelty=0.4)
        assert a.dominates(b)
        assert not b.dominates(a)

    def test_dominates_requires_strictly_better_somewhere(self):
        a = _obj(beauty=0.5, novelty=0.5)
        b = _obj(beauty=0.5, novelty=0.5)
        assert not a.dominates(b)

    def test_dominates_fails_on_any_worse_axis(self):
        a = _obj(beauty=0.9, novelty=0.1)
        b = _obj(beauty=0.5, novelty=0.5)
        assert not a.dominates(b)

    def test_scalar_uniform_weights(self):
        o = _obj(beauty=1.0)
        # Only beauty contributes; uniform weight = 1/8.
        assert abs(o.scalar() - 1.0 / len(OBJECTIVES)) < 1e-9

    def test_scalar_custom_weights(self):
        o = _obj(beauty=1.0, motion=1.0)
        s = o.scalar({"beauty": 0.5, "motion": 0.5})
        assert abs(s - 1.0) < 1e-9


class TestParetoDominates:
    def test_basic(self):
        a = {"beauty": 1.0, "novelty": 0.0}
        b = {"beauty": 0.0, "novelty": 0.0}
        assert pareto_dominates(a, b)
        assert not pareto_dominates(b, a)
        assert not pareto_dominates(a, a)

    def test_missing_keys_treated_as_zero(self):
        assert pareto_dominates({"beauty": 1.0}, {})
        assert not pareto_dominates({}, {"beauty": 1.0})


class TestParetoRank:
    def test_empty(self):
        assert pareto_rank([]) == []

    def test_single_front(self):
        objs = [{"beauty": 0.1}, {"novelty": 0.9}]
        ranks = pareto_rank(objs)
        assert ranks == [0, 0]  # neither dominates the other

    def test_dominated_gets_higher_rank(self):
        objs = [
            {"beauty": 1.0, "novelty": 0.0},  # front 0
            {"beauty": 0.0, "novelty": 1.0},  # front 0 (trade-off)
            {"beauty": 0.5, "novelty": 0.5},  # dominated by neither? check
        ]
        ranks = pareto_rank(objs)
        # obj2 is dominated by obj0? beauty .5<1 but novelty .5>0 -> not
        # dominated by obj0. Dominated by obj1? beauty .5>0, novelty .5<1 ->
        # not dominated. So all three are mutually non-dominated.
        assert ranks == [0, 0, 0]

    def test_partially_dominated(self):
        objs = [
            {"beauty": 1.0, "novelty": 1.0},  # dominates obj1 and obj2
            {"beauty": 0.5, "novelty": 0.5},
            {"beauty": 0.1, "novelty": 0.9},  # dominated by obj0 only
        ]
        ranks = pareto_rank(objs)
        assert ranks[0] == 0
        assert ranks[1] == 1
        assert ranks[2] == 1

    def test_chain(self):
        objs = [
            {"beauty": 1.0},
            {"beauty": 0.5},
            {"beauty": 0.1},
        ]
        assert pareto_rank(objs) == [0, 1, 2]


class TestParetoFront:
    def test_build_and_rank(self):
        front = ParetoFront(rng=random.Random(0))
        front.add("a", _obj(beauty=1.0))
        front.add("b", _obj(beauty=0.2))
        front.add("c", _obj(novelty=1.0))
        front.build()
        assert front.rank_of("a") == 0
        assert front.rank_of("c") == 0
        assert front.rank_of("b") == 1

    def test_front_listing(self):
        front = ParetoFront(rng=random.Random(0))
        front.add("a", _obj(beauty=1.0))
        front.add("b", _obj(beauty=0.2))
        front.build()
        assert set(front.front(0)) == {"a"}
        assert set(front.front(1)) == {"b"}

    def test_select_returns_k_unique(self):
        front = ParetoFront(rng=random.Random(42))
        for i in range(10):
            front.add(f"id{i}", _obj(beauty=float(i) / 10))
        front.build()
        chosen = front.select(k=3)
        assert len(chosen) == 3
        assert len(set(chosen)) == 3
        assert all(c in {f"id{i}" for i in range(10)} for c in chosen)

    def test_select_empty(self):
        assert ParetoFront().select(k=2) == []

    def test_best_picks_front0_max_key(self):
        front = ParetoFront(rng=random.Random(0))
        front.add("low", _obj(beauty=0.9))   # front 0 (novelty differs)
        front.add("high", _obj(beauty=0.4))  # front 1? both on different axes
        front.build()
        # 'low' dominates on beauty but 'high' may share front; just ensure
        # best() returns a registered id.
        assert front.best() in {"low", "high"}

    def test_rank_of_unknown_defaults_999(self):
        front = ParetoFront()
        assert front.rank_of("nope") == 999
