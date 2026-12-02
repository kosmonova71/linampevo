"""Tests for evo_bio.music_pressure — music-driven selection pressure."""

from evo_bio.music_pressure import MusicPressure, MusicSignature


class TestMusicSignature:
    def test_from_audio_clamps_and_sections(self):
        sig = MusicSignature.from_audio({"bass": 2.0, "mid": -1.0, "treb": 0.5})
        assert sig.bass == 1.0
        assert sig.mid == 0.0
        assert sig.treble == 0.5
        # energy = .5*1 + .3*0 + .2*.5 = .6 -> "verse"
        assert sig.section == "verse"

    def test_section_thresholds(self):
        assert MusicSignature.from_audio({"energy": 0.1}).section == "ambient"
        assert MusicSignature.from_audio({"energy": 0.5}).section == "verse"
        assert MusicSignature.from_audio({"energy": 0.9}).section == "buildup"
        assert MusicSignature.from_audio({"energy": 1.5}).section == "drop"

    def test_mood_detection(self):
        calm = MusicSignature.from_audio({"bass": 0.1, "mid": 0.1, "treb": 0.1})
        assert calm.mood == "calm"
        heavy = MusicSignature.from_audio(
            {"bass": 0.9, "mid": 0.8, "treb": 0.4, "energy": 0.9, "beat": 0.8}
        )
        assert heavy.mood == "aggressive"

    def test_dict_roundtrip(self):
        sig = MusicSignature.from_audio({"bass": 0.7, "energy": 0.8, "beat": 0.6})
        sig2 = MusicSignature.from_dict(sig.to_dict())
        assert sig2.bass == sig.bass
        assert sig2.section == sig.section
        assert sig2.mood == sig.mood

    def test_similarity_self_is_high(self):
        sig = MusicSignature(bass=0.5, mid=0.5, energy=0.5)
        assert sig.similarity(sig) > 0.99

    def test_feature_vector_length(self):
        assert len(MusicSignature().feature_vector()) == 12


class TestMusicPressure:
    def test_from_signature_carries_fields(self):
        sig = MusicSignature(bass=0.8, energy=0.9, section="drop", mood="aggressive")
        p = MusicPressure.from_signature(sig)
        assert p.bass == 0.8
        assert p.section == "drop"
        assert p.mood == "aggressive"

    def test_bass_rewards_structure_traits(self):
        p = MusicPressure(bass=0.9)
        rewards = p.reward_traits()
        assert "vortex" in rewards
        assert "mandelbrot" in rewards

    def test_low_energy_rewards_diffusion(self):
        p = MusicPressure(energy=0.2)
        rewards = p.reward_traits()
        assert "reaction_diffusion" in rewards
        assert "feedback" in rewards

    def test_treble_rewards_glow_particles(self):
        p = MusicPressure(treble=0.8)
        rewards = p.reward_traits()
        assert rewards.get("glow", 0) > 0
        assert rewards.get("particle_density", 0) > 0

    def test_pressure_for_scores_matching_traits(self):
        p = MusicPressure(bass=0.9)
        matching = p.pressure_for({"vortex": 1.0, "sdf": 1.0})
        unrelated = p.pressure_for({"unrelated_trait": 1.0})
        assert matching > unrelated
        assert unrelated == 0.0

    def test_pressure_for_capped_at_one(self):
        p = MusicPressure(bass=0.9, treble=0.9, beat=0.9, dynamic_range=0.9)
        score = p.pressure_for(dict.fromkeys(p.reward_traits(), 10.0))
        assert score <= 1.0

    def test_preferred_specialisations(self):
        assert MusicPressure(bass=0.9).preferred_specialisations()[0] == "geometric"
        assert "organic" in MusicPressure(energy=0.2).preferred_specialisations()

    def test_summary_keys(self):
        s = MusicPressure(bass=0.5).summary()
        assert "bass" in s and "bpm" in s and "dynamic_range" in s
