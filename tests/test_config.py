"""Tests for EvoConfig validation in __post_init__."""

from evo_visualizer.config import EvoConfig


class TestUnitIntervalFields:
    def test_feedback_alpha_clamped(self):
        assert EvoConfig(feedback_alpha=1.5).feedback_alpha == 1.0
        assert EvoConfig(feedback_alpha=-0.5).feedback_alpha == 0.0

    def test_rates_clamped(self):
        c = EvoConfig(
            sexual_reproduction_rate=2.0,
            hgt_rate=-1.0,
            niche_migration_rate=5.0,
        )
        assert c.sexual_reproduction_rate == 1.0
        assert c.hgt_rate == 0.0
        assert c.niche_migration_rate == 1.0

    def test_defaults_unchanged(self):
        c = EvoConfig()
        assert c.feedback_alpha == 0.85
        assert c.crossover_rate == 0.3


class TestPositiveFields:
    def test_resolutions_have_floor(self):
        c = EvoConfig(feedback_res=1, fitness_image_res=0, gpu_fitness_res=2)
        assert c.feedback_res >= 16
        assert c.fitness_image_res >= 8
        assert c.gpu_fitness_res >= 16

    def test_counts_have_floor(self):
        c = EvoConfig(max_species=0, camera_population_size=-3)
        assert c.max_species >= 1
        assert c.camera_population_size >= 1

    def test_memory_budgets_positive(self):
        c = EvoConfig(memory_budget_mb=0.0, replay_window_secs=-5.0)
        assert c.memory_budget_mb >= 16.0
        assert c.replay_window_secs >= 1.0


class TestOrderingConstraints:
    def test_mutation_strength_bounds(self):
        c = EvoConfig(mutation_strength=0.9, mutation_strength_min=0.5,
                      mutation_strength_max=0.2)
        assert c.mutation_strength_min <= c.mutation_strength_max
        assert c.mutation_strength_min <= c.mutation_strength <= c.mutation_strength_max

    def test_entropy_high_above_low(self):
        c = EvoConfig(entropy_high=0.1, entropy_low=0.5)
        assert c.entropy_high > c.entropy_low

    def test_history_max_above_min(self):
        c = EvoConfig(replay_max_frames=4, replay_max_frames_min=100,
                      lineage_max_records=5, lineage_max_records_min=500,
                      novelty_history_max=3, novelty_history_min=50)
        assert c.replay_max_frames >= c.replay_max_frames_min
        assert c.lineage_max_records >= c.lineage_max_records_min
        assert c.novelty_history_max >= c.novelty_history_min

    def test_memory_budget_covers_watchdog(self):
        c = EvoConfig(memory_budget_mb=100.0, memory_watchdog_mb=500.0)
        assert c.memory_budget_mb >= c.memory_watchdog_mb


class TestBoolCoercion:
    def test_enable_flags_become_bool(self):
        c = EvoConfig(enable_gpu_compute=1, enable_effects=0,
                      enable_spatial_ecosystem="yes")
        assert c.enable_gpu_compute is True
        assert c.enable_effects is False
        assert c.enable_spatial_ecosystem is True

    def test_from_dict_coerces_flags(self):
        c = EvoConfig.from_dict({"enable_gpu_compute": 1, "feedback_alpha": 7.0})
        assert c.enable_gpu_compute is True
        assert c.feedback_alpha == 1.0


class TestGpuFitnessWeights:
    def test_negative_weights_clamped(self):
        c = EvoConfig(gpu_fitness_weights={"beauty": -1.0, "motion": 0.5})
        assert c.gpu_fitness_weights["beauty"] == 0.0
        assert c.gpu_fitness_weights["motion"] == 0.5

    def test_non_dict_weights_preserved(self):
        c = EvoConfig()
        assert isinstance(c.gpu_fitness_weights, dict)


class TestFieldSections:
    def test_every_field_in_exactly_one_section(self):
        sections = EvoConfig.field_sections()
        all_fields = [f for names in sections.values() for f in names]
        assert sorted(all_fields) == sorted(EvoConfig.__dataclass_fields__)
        assert len(all_fields) == len(set(all_fields))

    def test_sections_follow_definition_order(self):
        fields = list(EvoConfig.__dataclass_fields__)
        sections = EvoConfig.field_sections()
        flattened = [f for names in sections.values() for f in names]
        assert flattened == fields

    def test_section_labels_cover_all_sections(self):
        from evo_visualizer.config import SECTION_LABELS

        assert set(SECTION_LABELS) == set(EvoConfig.field_sections())

    def test_section_dict_returns_current_values(self):
        c = EvoConfig(feedback_alpha=0.5, enable_effects=False)
        core = c.section_dict("core")
        assert core["feedback_alpha"] == 0.5
        effects = c.section_dict("effects")
        assert effects["enable_effects"] is False
        assert "feedback_alpha" not in effects

    def test_to_grouped_dict_matches_flat(self):
        c = EvoConfig(enable_gpu_compute=False)
        flat = c.to_dict()
        grouped = c.to_grouped_dict()
        regrouped = {k: v for section in grouped.values() for k, v in section.items()}
        assert regrouped == flat

    def test_unknown_section_empty(self):
        assert EvoConfig.section_fields("bogus") == []
        assert EvoConfig().section_dict("bogus") == {}
