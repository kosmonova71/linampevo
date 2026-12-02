from __future__ import annotations

from .base import ModuleSections, ModuleUniform, ShaderModule


class CosinePaletteModule(ShaderModule):
    """Inigo Quilez cosine palette."""

    def sections(self) -> ModuleSections:
        uniforms: list[ModuleUniform] = []
        pid = int(self.config.params.get("palette_id", 0))
        shift = self._uniform("colour_shift", 0.0, uniforms=uniforms)
        speed = self._uniform("shift_speed", 0.1, uniforms=uniforms)

        defines = (
            f"#define K_PAL_ID {pid}\n"
            f"#define K_PAL_SHIFT ({shift.name})\n"
            f"#define K_PAL_SPEED ({speed.name})\n"
        )

        header = (
            defines
            + """
vec3 evo_pal_hash(float n) {
    return fract(sin(vec3(n * 12.9898, n * 78.233 + 4.7, n * 37.719 + 9.2) + n * 0.173) * 43758.5453);
}

vec3 palette_cosine(float t, int palette_id, float colour_shift, float t_mod) {
    float shift = t_mod * colour_shift;
    vec3 a, b, c, d;

    if (palette_id == 0) {
        a = vec3(0.15, 0.20, 0.35);
        b = vec3(0.65, 0.25, 0.75);
        c = vec3(1.00, 0.95, 0.85);
        d = vec3(0.20, 0.40, 0.60);
    } else if (palette_id == 1) {
        a = vec3(0.05, 0.10, 0.20);
        b = vec3(0.90, 0.40, 0.20);
        c = vec3(2.00, 1.80, 1.60);
        d = vec3(0.00, 0.33, 0.67);
    } else if (palette_id == 2) {
        a = vec3(0.50, 0.50, 0.50);
        b = vec3(0.50, 0.50, 0.50);
        c = vec3(1.00, 1.00, 1.00);
        d = vec3(0.00, 0.33, 0.67);
    } else if (palette_id == 3) {
        a = vec3(0.80, 0.20, 0.20);
        b = vec3(0.20, 0.60, 0.80);
        c = vec3(2.00, 1.00, 1.50);
        d = vec3(0.00, 0.10, 0.20);
    } else if (palette_id == 4) {
        a = vec3(0.10, 0.30, 0.10);
        b = vec3(0.70, 0.90, 0.30);
        c = vec3(1.50, 2.00, 1.00);
        d = vec3(0.00, 0.50, 0.00);
    } else if (palette_id == 5) {
        a = vec3(0.20, 0.00, 0.30);
        b = vec3(0.80, 0.60, 0.90);
        c = vec3(1.00, 1.50, 2.00);
        d = vec3(0.30, 0.00, 0.50);
    } else if (palette_id == 6) {
        // Neon cyberpunk
        a = vec3(0.04, 0.02, 0.10);
        b = vec3(0.95, 0.40, 0.85);
        c = vec3(1.00, 0.80, 1.20);
        d = vec3(0.00, 0.33, 0.67);
    } else if (palette_id == 7) {
        // Magma
        a = vec3(0.30, 0.02, 0.00);
        b = vec3(0.85, 0.50, 0.15);
        c = vec3(0.80, 1.00, 1.40);
        d = vec3(0.10, 0.40, 0.70);
    } else if (palette_id == 8) {
        // Abyss ocean
        a = vec3(0.00, 0.04, 0.14);
        b = vec3(0.15, 0.55, 0.90);
        c = vec3(1.20, 0.90, 1.00);
        d = vec3(0.30, 0.60, 0.10);
    } else if (palette_id == 9) {
        // Ultraviolet
        a = vec3(0.14, 0.00, 0.28);
        b = vec3(0.60, 0.30, 0.90);
        c = vec3(1.00, 1.10, 0.90);
        d = vec3(0.00, 0.25, 0.50);
    } else if (palette_id == 10) {
        // Toxic
        a = vec3(0.00, 0.14, 0.04);
        b = vec3(0.50, 0.85, 0.30);
        c = vec3(1.10, 0.90, 1.30);
        d = vec3(0.50, 0.10, 0.60);
    } else if (palette_id == 11) {
        // Candy
        a = vec3(0.38, 0.05, 0.18);
        b = vec3(0.80, 0.40, 0.60);
        c = vec3(0.90, 1.20, 1.00);
        d = vec3(0.20, 0.50, 0.30);
    } else if (palette_id == 12) {
        // Arctic
        a = vec3(0.10, 0.18, 0.32);
        b = vec3(0.40, 0.60, 0.80);
        c = vec3(0.80, 1.00, 1.10);
        d = vec3(0.60, 0.20, 0.40);
    } else if (palette_id == 13) {
        // Solar flare
        a = vec3(0.48, 0.24, 0.00);
        b = vec3(0.70, 0.55, 0.20);
        c = vec3(1.30, 1.00, 0.80);
        d = vec3(0.00, 0.30, 0.50);
    } else if (palette_id == 14) {
        // Orchid
        a = vec3(0.20, 0.00, 0.24);
        b = vec3(0.70, 0.35, 0.65);
        c = vec3(0.90, 1.10, 1.20);
        d = vec3(0.40, 0.10, 0.60);
    } else if (palette_id == 15) {
        // Aurora borealis
        a = vec3(0.00, 0.18, 0.14);
        b = vec3(0.35, 0.75, 0.60);
        c = vec3(0.70, 1.30, 1.00);
        d = vec3(0.20, 0.50, 0.20);
    } else {
        // Procedural vivid palette: palette_id seeds a hash so every id
        // yields a unique saturated colour scheme.
        vec3 h1 = evo_pal_hash(float(palette_id) * 1.0);
        vec3 h2 = evo_pal_hash(float(palette_id) * 1.71 + 13.7);
        vec3 h3 = evo_pal_hash(float(palette_id) * 2.33 + 29.1);
        vec3 h4 = evo_pal_hash(float(palette_id) * 3.17 + 47.9);
        a = vec3(0.12) + 0.28 * h1;
        b = vec3(0.85) * (0.75 + 0.45 * h2);
        c = vec3(0.9) + 1.6 * h3;
        d = 3.0 * h4;
    }

    return a + b * cos(6.28318 * (c * t + d) + vec3(shift, shift + 2.094, shift + 4.189));
}
"""
        )

        call = "vec3 _pal_col = palette_cosine(hueT, K_PAL_ID, K_PAL_SHIFT, t * K_PAL_SPEED);"

        return ModuleSections(header=header, call=call, uniforms=uniforms)


class SpectralPaletteModule(ShaderModule):
    """Wavelength-based spectral palette."""

    def sections(self) -> ModuleSections:
        uniforms: list[ModuleUniform] = []
        wl = self._uniform("wavelength_shift", 0.0, uniforms=uniforms)
        disp = self._uniform("dispersion", 0.0, uniforms=uniforms)

        defines = f"#define K_SPEC_WL_SHIFT ({wl.name})\n#define K_SPEC_DISPERSION ({disp.name})\n"

        header = (
            defines
            + """
vec3 palette_spectral(float t, float wl_shift, float dispersion) {
    float wl = 380.0 + t * 400.0 + wl_shift * 100.0 + dispersion * 100.0 * sin(t * 5.0);
    vec3 c;
    if (wl < 440.0) {
        c = vec3(-(wl - 440.0) / 60.0, 0.0, 1.0);
    } else if (wl < 490.0) {
        c = vec3(0.0, (wl - 440.0) / 50.0, 1.0);
    } else if (wl < 510.0) {
        c = vec3(0.0, 1.0, -(wl - 510.0) / 20.0);
    } else if (wl < 580.0) {
        c = vec3((wl - 510.0) / 70.0, 1.0, 0.0);
    } else if (wl < 645.0) {
        c = vec3(1.0, -(wl - 645.0) / 65.0, 0.0);
    } else {
        c = vec3(1.0, 0.0, 0.0);
    }
    float fade = smoothstep(380.0, 420.0, wl) * smoothstep(780.0, 720.0, wl);
    vec3 col = c * fade;
    // Push saturation past 1.0 for punchier, more vivid spectral hues.
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(lum), col, 1.35);
    return clamp(col, 0.0, 1.0);
}
"""
        )

        call = "vec3 _pal_col = palette_spectral(hueT, K_SPEC_WL_SHIFT, K_SPEC_DISPERSION);"

        return ModuleSections(header=header, call=call, uniforms=uniforms)


class PlasmaPaletteModule(ShaderModule):
    """Plasma / organic palette."""

    def sections(self) -> ModuleSections:
        uniforms: list[ModuleUniform] = []
        speed = self._uniform("speed", 1.0, uniforms=uniforms)
        complexity = self._uniform("complexity", 1.0, uniforms=uniforms)
        sat = self._uniform("saturation", 1.0, uniforms=uniforms)

        defines = (
            f"#define K_PLASMA_SPEED ({speed.name})\n"
            f"#define K_PLASMA_COMPLEXITY ({complexity.name})\n"
            f"#define K_PLASMA_SAT ({sat.name})\n"
        )

        header = (
            defines
            + """
vec3 palette_plasma(float t, float speed, float complexity, float saturation) {
    float f = t * complexity * 6.28318 + speed * 0.5;
    vec3 col = vec3(
        sin(f),
        sin(f + 2.094),
        sin(f + 4.189)
    );
    col = col * 0.5 + 0.5;
    // Second harmonic keeps the channels decorrelated for livelier hues.
    col += 0.15 * vec3(
        sin(f * 2.0 + speed),
        sin(f * 2.0 + speed + 2.094),
        sin(f * 2.0 + speed + 4.189)
    );
    col = mix(vec3(0.5), col, saturation);
    return col * 1.2;
}
"""
        )

        call = "vec3 _pal_col = palette_plasma(hueT, K_PLASMA_SPEED, K_PLASMA_COMPLEXITY, K_PLASMA_SAT);"

        return ModuleSections(header=header, call=call, uniforms=uniforms)
