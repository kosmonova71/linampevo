"""Tests for evo_bio.gene_usage_tracking — gene lifecycle tracking."""

import pytest

from evo_bio.gene_usage_tracking import (
    GeneStatus,
    GeneUsageTracker,
    MutationOperatorTracker,
)


class TestGeneUsageTracker:
    def test_unknown_gene_is_active(self):
        t = GeneUsageTracker()
        assert t.status("ghost") == GeneStatus.ACTIVE
        assert t.weights(["ghost"])["ghost"] == 1.0

    def test_dormant_after_many_nonvisual_mutations(self):
        t = GeneUsageTracker(dormant_after=10)
        for _ in range(10):
            t.record_mutation(["dead_gene"], visual_changed=False)
        assert t.status("dead_gene") == GeneStatus.DORMANT
        assert t.weights()["dead_gene"] == pytest.approx(0.02)

    def test_protected_after_successes(self):
        t = GeneUsageTracker(protected_after=5, dormant_after=50)
        for _ in range(5):
            t.record_mutation(["good"], visual_changed=True)
            t.record_fitness_change(["good"], 0.1)
            t.record_survival(["good"], survived=True)
        assert t.status("good") == GeneStatus.PROTECTED
        assert t.weights()["good"] == pytest.approx(2.5)

    def test_harmful_after_failures(self):
        t = GeneUsageTracker(harmful_after=5, dormant_after=50, protected_after=2)
        for _ in range(5):
            t.record_mutation(["bad"], visual_changed=True)
            t.record_fitness_change(["bad"], -0.2)
        assert t.status("bad") == GeneStatus.HARMFUL
        assert t.weights()["bad"] == pytest.approx(0.08)

    def test_fitness_deltas_capped_at_64(self):
        t = GeneUsageTracker()
        for i in range(100):
            t.record_fitness_change(["g"], float(i))
        rec = t._records["g"]
        assert len(rec.fitness_deltas) == 64
        assert rec.fitness_deltas[-1] == 99.0

    def test_survival_ignored_when_false(self):
        t = GeneUsageTracker()
        t.record_survival(["g"], survived=False)
        # False survivals are ignored entirely — no record is created.
        assert "g" not in t._records

    def test_module_weight_averages(self):
        t = GeneUsageTracker(dormant_after=10)
        for _ in range(10):
            t.record_mutation(["warp.strength"], visual_changed=False)
        w = t.module_weight("warp", ["strength", "speed"])
        # strength is dormant (0.02), speed unknown (1.0) -> avg 0.51
        assert w == pytest.approx(0.51)

    def test_summary_counts(self):
        t = GeneUsageTracker(dormant_after=10)
        for _ in range(10):
            t.record_mutation(["d"], visual_changed=False)
        s = t.summary()
        assert s["total_genes"] == 1
        assert s["status_counts"]["dormant"] == 1
        assert s["total_mutations"] == 10

    def test_reset(self):
        t = GeneUsageTracker()
        t.record_mutation(["x"])
        t.reset()
        assert t._records == {}
        assert t.status("x") == GeneStatus.ACTIVE


class TestMutationOperatorTracker:
    def test_success_rate_default(self):
        t = MutationOperatorTracker()
        assert t.success_rate("never_seen") == 0.5

    def test_record_and_rates(self):
        t = MutationOperatorTracker()
        t.record("op_a", accepted=True, fitness_delta=0.1)
        t.record("op_a", accepted=False)
        t.record("op_a", accepted=True, fitness_delta=0.2)
        assert t._attempts["op_a"] == 3
        assert t._accepts["op_a"] == 2
        assert t.success_rate("op_a") == pytest.approx(2 / 3)
        assert t.avg_fitness_delta("op_a") == pytest.approx(0.15)

    def test_weights_normalized(self):
        t = MutationOperatorTracker(["a", "b"])
        t.record("a", accepted=True, fitness_delta=1.0)
        t.record("b", accepted=False)
        w = t.weights()
        assert set(w) == {"a", "b"}
        assert sum(w.values()) == pytest.approx(1.0)
        assert w["a"] > w["b"]

    def test_choose_returns_known_operator(self):
        t = MutationOperatorTracker(["only"])
        for _ in range(20):
            assert t.choose() == "only"

    def test_choose_empty_returns_none(self):
        assert MutationOperatorTracker().choose() is None

    def test_stats_shape(self):
        t = MutationOperatorTracker(["x"])
        t.record("x", accepted=True)
        s = t.stats()
        assert s["operators"]["x"]["attempts"] == 1
        assert "weights" in s
