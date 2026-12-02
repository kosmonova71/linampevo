"""Tests for evo_visualizer.population — population evolution loop."""

import pytest

from evo_visualizer.population import Population


@pytest.fixture
def small_pop():
    return Population(size=4, crossover_rate=0.5)


class TestPopulationInit:
    def test_size_and_generation(self, small_pop):
        assert len(small_pop.organisms) == 4
        assert small_pop._generation == 0

    def test_size_clamped_to_at_least_one(self):
        pop = Population(size=0)
        assert len(pop.organisms) == 1

    def test_elite_fraction_clamped(self):
        pop = Population(size=4, elite_fraction=0.9)
        assert pop._elite_fraction == 0.5

    def test_stats_shape(self, small_pop):
        s = small_pop.stats()
        for key in (
            "size",
            "generation",
            "best_fitness",
            "unique_lineages",
            "num_species",
            "diversity",
            "mutation_rate",
        ):
            assert key in s
        assert s["size"] == 4


class TestPopulationEvolve:
    def test_evolve_increments_generation(self, small_pop):
        small_pop.evolve(lambda g: 0.5)
        assert small_pop._generation == 1
        assert len(small_pop.organisms) == 4

    def test_evolve_preserves_size_over_generations(self, small_pop):
        for _ in range(3):
            small_pop.evolve(lambda g: 0.5)
        assert len(small_pop.organisms) == 4
        assert small_pop._generation == 3

    def test_best_returns_organism(self, small_pop):
        small_pop.evolve(lambda g: 0.5)
        best = small_pop.best()
        assert best is not None
        assert best in small_pop.organisms

    def test_best_empty_population(self):
        pop = Population(size=1)
        pop.organisms.clear()
        assert pop.best() is None

    def test_evolve_with_varying_fitness(self, small_pop):
        counter = {"n": 0}

        def fitness(g):
            counter["n"] += 1
            return (counter["n"] % 7) / 7.0

        small_pop.evolve(fitness)
        assert small_pop._best_fitness >= 0.0
