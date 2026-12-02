"""EvoRenderer mixin: Spatial ecosystem rendering: organisms, LOD, culling."""

from __future__ import annotations

import array
import logging
import math
import time

from OpenGL import GL

from evo_visualizer.constants import QUAD_VERTEX_COUNT
from evo_visualizer.ecosystem import EnhancedSpatialEcosystem, SpatialOrganism
from evo_visualizer.layout import compute_spatial_layout

_SPATIAL_MODE_IDS = {
    "territories": 0.0,
    "colonies": 1.0,
    "clouds": 2.0,
    "flocks": 3.0,
    "cells": 4.0,
    "islands": 5.0,
    "veins": 6.0,
}

_SPATIAL_BLEND_IDS = {"hard": 0.0, "soft": 1.0, "glow": 2.0, "fluid": 3.0}
logger = logging.getLogger("evo_visualizer.renderer")




class SpatialRenderMixin:
    def _init_resource_texture(self) -> None:
        """Create the GPU resource-field texture (specs 48, 60)."""
        if self.ecosystem is None:
            return
        w = self.ecosystem.field.w
        h = self.ecosystem.field.h
        self._resource_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._resource_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0, GL.GL_RGBA, GL.GL_FLOAT, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        self._resource_tex_size = (w, h)
        self._init_resource_volume_texture()

    def _init_resource_volume_texture(self) -> None:
        """Create the GPU 3D resource-field texture (GL_TEXTURE_3D).

        Stores the full ``w x h x d`` resource volume so organism shaders
        can sample resources at their own depth coordinate.
        """
        if self.ecosystem is None:
            return
        field = self.ecosystem.field
        w, h = field.w, field.h
        d = getattr(field, "d", 1)
        if d < 2:
            return
        try:
            self._resource_vol_tex = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_3D, self._resource_vol_tex)
            GL.glTexImage3D(
                GL.GL_TEXTURE_3D,
                0,
                GL.GL_RGBA16F,
                w,
                h,
                d,
                0,
                GL.GL_RGBA,
                GL.GL_FLOAT,
                None,
            )
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_R, GL.GL_CLAMP_TO_EDGE)
            GL.glBindTexture(GL.GL_TEXTURE_3D, 0)
            self._resource_vol_size = (w, h, d)
        except Exception as e:
            self._logger.debug("3D resource texture init failed: %s", e)
            self._resource_vol_tex = None
            self._resource_vol_size = (0, 0, 0)

    def _upload_resource_texture(self) -> None:
        if self.ecosystem is None:
            return
        field = self.ecosystem.field
        if self._resource_tex is not None:
            data = field.rgba_array()
            w, h = self._resource_tex_size
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._resource_tex)
            GL.glTexSubImage2D(
                GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGBA, GL.GL_FLOAT, data.tobytes()
            )
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        if self._resource_vol_tex is not None:
            vol = field.rgba_volume()
            if vol is not None:
                w, h, d = self._resource_vol_size
                GL.glBindTexture(GL.GL_TEXTURE_3D, self._resource_vol_tex)
                GL.glTexSubImage3D(
                    GL.GL_TEXTURE_3D,
                    0,
                    0,
                    0,
                    0,
                    w,
                    h,
                    d,
                    GL.GL_RGBA,
                    GL.GL_FLOAT,
                    vol.tobytes(),
                )
                GL.glBindTexture(GL.GL_TEXTURE_3D, 0)

    def _upload_org_map_atlas(self) -> None:
        """Pack every organism's four maps into one GPU texture (spec 31).

        Uses :class:`TextureAtlasPacker` for efficient shelf-based packing
        and :class:`BindlessTextureArray` for bindless sampler access,
        eliminating per-organism texture binds.

        Channels per texel: R=food, G=pheromone, B=danger, A=territory. One
        tile per organism; each organism's shader samples only its own tile.
        """
        eco = self.ecosystem
        adv = getattr(eco, "advanced", None) if eco is not None else None
        if adv is None or not hasattr(adv, "map_atlas_frame"):
            return
        frame = adv.map_atlas_frame()
        if frame is None:
            return
        buf, atlas = frame
        w, h = int(atlas.width), int(atlas.height)
        if w <= 0 or h <= 0:
            return
        if hasattr(buf, "tobytes"):
            payload = buf.tobytes()
        else:
            payload = array.array("f", buf).tobytes()

        # Use the atlas packer for efficient tile packing.
        packer = getattr(self, "_atlas_packer", None)
        if packer is not None and packer.available:
            org_id = id(self)
            # pack_tile uploads the pixel data immediately by default,
            # so the explicit update_tile + upload() below are redundant.
            tile = packer.pack_tile(org_id, payload, tile_w=w, tile_h=h)
            if tile is not None:
                self._org_map_tex = packer.texture_id()
                self._org_map_size = (w, h)
                self._org_map_atlas_packer = packer
                return

        # Fallback: direct upload.
        if self._org_map_tex is None:
            self._org_map_tex = GL.glGenTextures(1)
            self._org_map_size = (0, 0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._org_map_tex)
        if self._org_map_size != (w, h):
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0, GL.GL_RGBA, GL.GL_FLOAT, payload
            )
            # NEAREST so tiles never bleed into each other across the atlas.
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            self._org_map_size = (w, h)
        else:
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGBA, GL.GL_FLOAT, payload)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    def _spatialize_shader(self, src: str) -> str:
        """Inject territory + species + spatial-mode uniforms into a generated shader.

        ``sample_uv`` is remapped to global world coordinates so feedback
        trails persist across the whole world, while the organism's own pattern
        still uses its local ``v_uv``.
        """
        if "u_territory_min" in src:
            return src
        decl = (
            "\nuniform vec2 u_territory_min;\n"
            "uniform vec2 u_territory_size;\n"
            "uniform float u_org_energy;\n"
            "uniform vec3 u_org_tint;\n"
            "uniform sampler2D u_resource_tex;\n"
            "uniform sampler3D u_resource_vol;\n"
            "uniform float u_org_depth;\n"
            "uniform sampler2D u_world_tex;\n"
            "uniform sampler2D u_world_tex2;\n"
            "uniform sampler2D u_org_maps;\n"
            "uniform vec2 u_org_map_uv_min;\n"
            "uniform vec2 u_org_map_uv_size;\n"
            "uniform float u_org_map_strength;\n"
            "uniform float u_spatial_mode;\n"
            "uniform float u_spatial_blend;\n"
            "uniform float u_spatial_group;\n"
            "uniform vec2 u_spatial_group_cx;\n"
        )
        src = src.replace("void main() {", decl + "void main() {", 1)
        src = src.replace(
            "    vec2 sample_uv = v_uv;",
            "    vec2 sample_uv = u_territory_min + v_uv * u_territory_size;",
            1,
        )
        return src.replace(
            "    fragColor = vec4(col, 1.0);",
            "    vec4 rfield = texture(u_resource_vol, vec3(u_territory_min + v_uv * u_territory_size, u_org_depth));\n"
            "    col += rfield.rgb * 0.15;\n"
            "    vec4 world = texture(u_world_tex, u_territory_min + v_uv * u_territory_size);\n"
            "    col += vec3(1.0, 0.3, 0.0) * world.r * 0.15;\n"
            "    col += vec3(0.3, 0.9, 0.2) * world.g * 0.12;\n"
            "    col += vec3(0.2, 0.4, 1.0) * world.b * 0.10;\n"
            "    col = mix(col, col * (0.35 + 0.65 * u_org_tint), world.a * 0.15);\n"
            "    vec4 world2 = texture(u_world_tex2, u_territory_min + v_uv * u_territory_size);\n"
            "    col += vec3(0.9, 0.1, 0.05) * world2.r * 0.12;\n"
            "    col += vec3(0.5, 0.2, 0.9) * world2.g * 0.10;\n"
            "    col += vec3(0.5, 0.45, 0.4) * world2.b * 0.08;\n"
            "    col *= mix(0.2, 1.0, clamp(u_org_energy, 0.0, 1.0));\n"
            "    col = mix(col, col * (0.35 + 0.65 * u_org_tint), 0.55);\n"
            "    // Spec 31: composite this organism's own four maps so evolution\n"
            "    // (food seeking, pheromone trails, danger memory, territory\n"
            "    // claiming) becomes visible right inside its territory.\n"
            "    vec2 map_uv = u_org_map_uv_min + clamp(v_uv, 0.0, 1.0) * u_org_map_uv_size;\n"
            "    vec4 omap = texture(u_org_maps, map_uv);\n"
            "    float m_food = omap.r;\n"
            "    float m_phero = omap.g;\n"
            "    float m_danger = omap.b;\n"
            "    float m_terr = omap.a;\n"
            "    float ms = u_org_map_strength;\n"
            "    // Spatial mode blending\n"
            "    float sp_mode = u_spatial_mode + 0.5;\n"
            "    // uv already exists in scope (vec2 uv = v_uv; from assembler), no re-declaration needed\n"
            "    // Colonies: shared group color bleeds from colony center\n"
            "    if (sp_mode > 1.5 && sp_mode < 2.5) {\n"
            "        float gc_d = length(uv - (u_spatial_group_cx - u_territory_min) / u_territory_size);\n"
            "        float gc = smoothstep(0.7, 0.0, gc_d) * 0.25;\n"
            "        col = mix(col, u_org_tint * 1.4, gc);\n"
            "    }\n"
            "    // Cells: bright Voronoi boundary\n"
            "    if (sp_mode > 4.5 && sp_mode < 5.5) {\n"
            "        float edge = smoothstep(0.02, 0.05, abs(uv.x - 0.5)) + smoothstep(0.02, 0.05, abs(uv.y - 0.5));\n"
            "        col += vec3(0.3, 0.6, 1.0) * edge * 0.4;\n"
            "    }\n"
            "    // Islands: water-edge tint\n"
            "    if (sp_mode > 5.5 && sp_mode < 6.5) {\n"
            "        float edge = smoothstep(0.01, 0.06, uv.x) * smoothstep(0.01, 0.06, 1.0 - uv.x)\n"
            "                   * smoothstep(0.01, 0.06, uv.y) * smoothstep(0.01, 0.06, 1.0 - uv.y);\n"
            "        col = mix(vec3(0.0, 0.15, 0.4), col, edge);\n"
            "    }\n"
            "    // Veins: pulse along connections\n"
            "    if (sp_mode > 6.5) {\n"
            "        float pulse = 0.5 + 0.5 * sin(u_time * 4.0 + uv.x * 20.0);\n"
            "        col = mix(col, u_org_tint * 1.3, pulse * 0.3 * (1.0 - abs(uv.y - 0.5) * 2.0));\n"
            "    }\n"
            "    // Soft blend falloff for clouds and soft territory\n"
            "    if (u_spatial_blend > 0.5 && u_spatial_blend < 1.5) {\n"
            "        float d = length(uv - 0.5) * 2.0;\n"
            "        col *= 1.0 - smoothstep(0.6, 1.0, d) * 0.4;\n"
            "    }\n"
            "    col += vec3(0.9, 0.85, 0.35) * m_food * 0.5 * ms;\n"
            "    col = mix(col, vec3(0.2, 0.9, 0.7), clamp(m_phero * 0.6 * ms, 0.0, 0.7));\n"
            "    col = mix(col, vec3(1.0, 0.12, 0.1), clamp(m_danger * 0.8 * ms, 0.0, 0.85));\n"
            "    float border = smoothstep(0.35, 0.5, abs(uv.x - 0.5)) + smoothstep(0.35, 0.5, abs(uv.y - 0.5));\n"
            "    col += u_org_tint * m_terr * border * 0.4 * ms;\n"
            "    col *= (0.65 + 0.5 * m_terr * ms);\n"
            "    fragColor = vec4(col, 1.0);",
            1,
        )

    def _get_eco_program(self, org: SpatialOrganism, lod_tier: int = 2) -> int | None:
        is_camera = hasattr(org, "genome") and hasattr(org.genome, "FLOAT_GENES")
        if is_camera:
            key = f"camera_organism:{id(org)}"
            prog = self._eco_programs.get(key)
            if prog is None:
                try:
                    prog = self._compile_program(self.VERTEX_SHADER, self.CAMERA_ORGANISM_FRAG)
                    self._eco_programs[key] = prog
                except Exception as e:
                    self._logger.debug(f"Camera organism shader compile failed: {e}")
                    return None
            return prog

        lod_tag = f"lod{lod_tier}:"
        key = lod_tag + str(self.shader_cache.key(org.genome))
        prog = self._eco_programs.get(key)
        if prog is None:
            genome = org.genome
            raymarch = None
            fractal = None
            post = list(genome.post)
            if lod_tier <= 0:
                raymarch = 12
                fractal = 2
                post = [p for p in post if p in ("glow", "feedback")]
            elif lod_tier == 1:
                raymarch = 24
                fractal = 3
                post = [p for p in post if p in ("glow", "feedback", "distortion")]
            lod_genome = genome.clone()
            lod_genome.post = post
            if fractal is not None:
                lod_genome.field_params["fractal_layers"] = min(
                    int(lod_genome.field_params.get("fractal_layers", 4)), fractal
                )
            if raymarch is not None and "march_steps" in lod_genome.field_params:
                lod_genome.field_params["march_steps"] = min(
                    int(lod_genome.field_params.get("march_steps", 48)), raymarch
                )
            try:
                frag = self.shader_factory.generate(
                    lod_genome, brightness=1.0, feedback_alpha=0.85
                )[0]
                frag = self._spatialize_shader(frag)
                if self.multi_species is not None:
                    try:
                        frag = self.multi_species.species_shader_injections(org, frag)
                    except (AttributeError, TypeError, ValueError) as e:
                        self._logger.debug("Multi-species shader injection failed: %s", e)
                # Try loading a cached binary before compiling from source.
                bin_cache = getattr(self, "_perf_shader_bin_cache", None)
                source_hash = hash(frag)
                if bin_cache is not None and bin_cache.available:
                    try:
                        new_prog = self._compile_program(self.VERTEX_SHADER, frag)
                        if bin_cache.try_load(new_prog, str(source_hash)):
                            self._eco_programs[key] = new_prog
                            if self.ecosystem is not None:
                                self._eco_used[key] = self.ecosystem.step_count
                            return new_prog
                    except (GL.error.GLError, TypeError, ValueError) as e:
                        self._logger.debug("Shader binary cache load failed: %s", e)
                prog = self._compile_program(self.VERTEX_SHADER, frag)
                self._eco_programs[key] = prog
                # Cache the binary for future sessions.
                if bin_cache is not None and bin_cache.available:
                    try:
                        bin_cache.store(prog, str(source_hash))
                    except (AttributeError, TypeError, ValueError) as e:
                        self._logger.debug("Shader binary cache store failed: %s", e)
            except Exception as e:
                self._logger.error(f"Eco shader compile failed for {getattr(org, 'id', '?')}: {e}")
                prog = None
        if prog is not None and self.ecosystem is not None:
            self._eco_used[key] = self.ecosystem.step_count
        return prog

    def _bind_eco_program(self, program: int) -> dict[str, int]:
        if program == self._cur_eco_prog and program in self._eco_loc:
            return self._eco_loc[program]
        GL.glUseProgram(program)
        self._cur_eco_prog = program
        loc = {
            "time": GL.glGetUniformLocation(program, "u_time"),
            "res": GL.glGetUniformLocation(program, "u_resolution"),
            "bass": GL.glGetUniformLocation(program, "bass"),
            "mid": GL.glGetUniformLocation(program, "mid"),
            "treb": GL.glGetUniformLocation(program, "treble"),
            "prev": GL.glGetUniformLocation(program, "previous_frame"),
            "tmin": GL.glGetUniformLocation(program, "u_territory_min"),
            "tsize": GL.glGetUniformLocation(program, "u_territory_size"),
            "energy": GL.glGetUniformLocation(program, "u_org_energy"),
            "tint": GL.glGetUniformLocation(program, "u_org_tint"),
            "restex": GL.glGetUniformLocation(program, "u_resource_tex"),
            "restex3d": GL.glGetUniformLocation(program, "u_resource_vol"),
            "orgdepth": GL.glGetUniformLocation(program, "u_org_depth"),
            "worldtex": GL.glGetUniformLocation(program, "u_world_tex"),
            "worldtex2": GL.glGetUniformLocation(program, "u_world_tex2"),
            "orgmaps": GL.glGetUniformLocation(program, "u_org_maps"),
            "mapmin": GL.glGetUniformLocation(program, "u_org_map_uv_min"),
            "mapsize": GL.glGetUniformLocation(program, "u_org_map_uv_size"),
            "mapstr": GL.glGetUniformLocation(program, "u_org_map_strength"),
            "spatial_mode": GL.glGetUniformLocation(program, "u_spatial_mode"),
            "spatial_blend": GL.glGetUniformLocation(program, "u_spatial_blend"),
            "spatial_group": GL.glGetUniformLocation(program, "u_spatial_group"),
            "spatial_group_cx": GL.glGetUniformLocation(program, "u_spatial_group_cx"),
        }
        # Animation uniforms for spatial organisms
        anim_names = [
            "anim_zoom",
            "anim_rot",
            "anim_cx",
            "anim_cy",
            "anim_dx",
            "anim_dy",
            "anim_sx",
            "anim_sy",
            "anim_warp",
            "anim_wave_r",
            "anim_wave_g",
            "anim_wave_b",
            "anim_wave_x",
            "anim_wave_y",
            "anim_ob_size",
            "anim_ob_r",
            "anim_ob_g",
            "anim_ob_b",
            "anim_ob_a",
            "anim_ib_size",
            "anim_ib_r",
            "anim_ib_g",
            "anim_ib_b",
            "anim_ib_a",
            "anim_mv_x",
            "anim_mv_y",
            "anim_mv_l",
            "anim_mv_r",
            "anim_mv_g",
            "anim_mv_b",
            "anim_mv_a",
        ]
        for name in anim_names:
            loc[name] = GL.glGetUniformLocation(program, name)
        self._eco_loc[program] = loc
        return loc

    def _draw_organism(
        self,
        org: SpatialOrganism,
        program: int,
        prev_tex: int,
        W: int,
        H: int,
        rect,
        t: float,
        bass: float,
        mid: float,
        treb: float,
        world_tex: int = 0,
        world_tex2: int = 0,
        lod_tier: int = 2,
        spatial_mode: str = "territories",
        spatial_blend: str = "soft",
    ) -> None:
        loc = self._bind_eco_program(program)
        x0, y0, w, h = rect
        iw = max(1, int(w))
        ih = max(1, int(h))
        GL.glViewport(int(x0), int(y0), iw, ih)
        GL.glScissor(int(x0), int(y0), iw, ih)

        if loc["time"] >= 0:
            GL.glUniform1f(loc["time"], float(t))
        if loc["res"] >= 0:
            GL.glUniform2f(loc["res"], float(w), float(h))
        if loc["bass"] >= 0:
            GL.glUniform1f(loc["bass"], float(bass))
        if loc["mid"] >= 0:
            GL.glUniform1f(loc["mid"], float(mid))
        if loc["treb"] >= 0:
            GL.glUniform1f(loc["treb"], float(treb))

        gmin_x = x0 / W
        gmin_y = y0 / H
        gsize_x = w / W
        gsize_y = h / H
        if loc["tmin"] >= 0:
            GL.glUniform2f(loc["tmin"], gmin_x, gmin_y)
        if loc["tsize"] >= 0:
            GL.glUniform2f(loc["tsize"], gsize_x, gsize_y)

        en = max(
            0.0, min(1.0, org.energy / (self.ecosystem.max_energy if self.ecosystem else 3.0))
        )
        if loc["energy"] >= 0:
            GL.glUniform1f(loc["energy"], en)

        tint = (1.0, 1.0, 1.0)
        if self.ecosystem is not None and org.species in self.ecosystem.species:
            tint = self.ecosystem.species[org.species].color
        if loc["tint"] >= 0:
            GL.glUniform3f(loc["tint"], float(tint[0]), float(tint[1]), float(tint[2]))

        if loc["restex"] >= 0 and self._resource_tex is not None:
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._resource_tex)
            GL.glUniform1i(loc["restex"], 1)
        if loc.get("restex3d", -1) >= 0 and self._resource_vol_tex is not None:
            GL.glActiveTexture(GL.GL_TEXTURE5)
            GL.glBindTexture(GL.GL_TEXTURE_3D, self._resource_vol_tex)
            GL.glUniform1i(loc["restex3d"], 5)
        if loc.get("orgdepth", -1) >= 0:
            GL.glUniform1f(
                loc["orgdepth"],
                float(org.pos[2]) if len(getattr(org, "pos", ())) > 2 else 0.5,
            )
        if loc.get("worldtex", -1) >= 0 and world_tex:
            GL.glActiveTexture(GL.GL_TEXTURE2)
            GL.glBindTexture(GL.GL_TEXTURE_2D, world_tex)
            GL.glUniform1i(loc["worldtex"], 2)
        if loc.get("worldtex2", -1) >= 0:
            GL.glActiveTexture(GL.GL_TEXTURE4)
            GL.glBindTexture(GL.GL_TEXTURE_2D, world_tex2)
            GL.glUniform1i(loc["worldtex2"], 4)
        # Spec 31: bind the per-organism map atlas and this organism's tile.
        # The atlas is bound once on texture unit 3 and each organism only
        # uploads its own tile UVs -- no per-org texture bind, no bindless
        # handle (which would require a uint64_t uniform the generated
        # shaders never declare).
        if loc.get("orgmaps", -1) >= 0 and self._org_map_tex:
            GL.glActiveTexture(GL.GL_TEXTURE3)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._org_map_tex)
            GL.glUniform1i(loc["orgmaps"], 3)
            umin = (0.0, 0.0)
            usize = (0.0, 0.0)
            strength = float(getattr(self._config, "organism_map_strength", 0.6))
            atlas_packer = getattr(self, "_org_map_atlas_packer", None)
            if atlas_packer is not None and atlas_packer.available:
                tile = atlas_packer.tile_for(id(org))
                if tile is not None:
                    umin = (tile.texcoord_u, tile.texcoord_v)
                    usize = (tile.texcoord_w, tile.texcoord_h)
            if loc.get("mapmin", -1) >= 0:
                GL.glUniform2f(loc["mapmin"], umin[0], umin[1])
            if loc.get("mapsize", -1) >= 0:
                GL.glUniform2f(loc["mapsize"], usize[0], usize[1])
            if loc.get("mapstr", -1) >= 0:
                GL.glUniform1f(loc["mapstr"], strength)

        if loc["prev"] >= 0:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, prev_tex)
            GL.glUniform1i(loc["prev"], 0)

        # Spatial mode uniforms
        mode_id = _SPATIAL_MODE_IDS.get(spatial_mode, 0.0)
        if loc.get("spatial_mode", -1) >= 0:
            GL.glUniform1f(loc["spatial_mode"], mode_id)
        if loc.get("spatial_blend", -1) >= 0:
            GL.glUniform1f(
                loc["spatial_blend"], _SPATIAL_BLEND_IDS.get(spatial_blend, 1.0)
            )
        if loc.get("spatial_group", -1) >= 0:
            GL.glUniform1f(loc["spatial_group"], float(getattr(org, "_group_id", 0)))
        if loc.get("spatial_group_cx", -1) >= 0:
            GL.glUniform2f(
                loc["spatial_group_cx"], float(org._group_center[0]), float(org._group_center[1])
            )

        # Animation uniforms (Milkdrop-style per-frame animation). Both the
        # feedback and screen passes run within the same frame, so the values
        # are computed once per organism per frame into _frame_anim_uniforms.
        anim_cache = getattr(self, "_frame_anim_uniforms", None)
        if anim_cache is None:
            anim_values = (
                org.genome.get_animation_uniforms()
                if hasattr(org, "genome") and hasattr(org.genome, "get_animation_uniforms")
                else None
            )
        else:
            anim_values = anim_cache.get(id(org))
        if anim_values:
            for name, value in anim_values.items():
                u_loc = loc.get(name, -1)
                if u_loc >= 0:
                    GL.glUniform1f(u_loc, float(value))

        # Rasterise this organism's territory. The caller binds the shared
        # fullscreen-quad VAO before the loop and this method sets the
        # per-organism scissor box + viewport, so this draw is what actually
        # executes the organism's shader for its rect. Without it every
        # organism pass is pure state setup and the spatial view stays black.
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, QUAD_VERTEX_COUNT)

    def _compute_spatial_layout(self, orgs: list, W: int, H: int) -> list:
        """Compute pixel territory rectangles using the configured spatial mode."""
        return compute_spatial_layout(
            orgs,
            W,
            H,
            mode=getattr(self._config, "spatial_mode", "territories"),
            enable_3d=getattr(self._config, "enable_spatial_3d", True),
            voronoi_cache=self._voronoi_cache,
        )

    def _build_indirect_commands(
        self, orgs: list, rects: list, lod_tiers: list, W: int, H: int
    ) -> int:
        """Build GL_DRAW_INDIRECT_BUFFER commands for batch organism rendering.

        .. deprecated:: disabled
           Unconditionally returns 0 and never fills the command buffer.
           Each organism requires its own program, viewport/scissor, uniform
           set and texture bindings (see :meth:`_draw_organism`), but an
           indirect batch binds a *single* program for every command, so the
           commands built here would render every organism with whichever
           program happened to be current. Callers must use the direct
           per-organism loop in :meth:`_render_spatial` until the shaders and
           the organism SSBO support explicit per-organism indexing.
        """
        return 0

    def _write_org_ssbo(self, orgs: list, W: int, H: int) -> int:
        """Write organism parameters into the persistent SSBO.

        Returns the number of organisms written.
        """
        org_ssbo = getattr(self, "_perf_org_ssbo", None)
        if org_ssbo is None or not org_ssbo.available:
            return 0
        eco = self.ecosystem
        max_energy = eco.max_energy if eco and hasattr(eco, "max_energy") else 3.0
        return org_ssbo.write_organisms(
            orgs,
            get_params=lambda org: [
                float(org.pos[0]),
                float(org.pos[1]),
                float(org.energy) / max(max_energy, 0.01),
                float(getattr(org, "radius", 0.1)),
                float(getattr(org, "_lod_tier", 2)),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        )

    def _prune_eco_programs(self) -> None:
        if self.ecosystem is None:
            return
        cur = self.ecosystem.step_count
        # Count program references up front: multiple keys can share one GL
        # program, and it must only be deleted once no key references it.
        ref_counts: dict[int, int] = {}
        for prog in self._eco_programs.values():
            ref_counts[prog] = ref_counts.get(prog, 0) + 1
        for key in list(self._eco_programs.keys()):
            if cur - self._eco_used.get(key, -9999) > 180:
                prog = self._eco_programs.pop(key)
                ref_counts[prog] -= 1
                if ref_counts[prog] <= 0:
                    try:
                        GL.glDeleteProgram(prog)
                    except Exception as e:
                        logger.debug("Failed to delete GL program %s: %s", prog, e)
                self._eco_loc.pop(prog, None)
                self._eco_used.pop(key, None)

    def _compute_lod_tiers_sim(self, organisms: list, W: int, H: int) -> None:
        """Compute LOD tiers for simulation step (before render).

        This is called before the simulation step so the CPU update path can
        skip expensive subsystems for far organisms.
        """
        if not self._config_get("enable_adaptive_lod", False, bool):
            for org in organisms:
                org._lod_tier = 2
            return

        lod_near = self._config_get("lod_near_px", 32.0, float)
        lod_far = self._config_get("lod_far_px", 16.0, float)
        min_dim = float(min(W, H))

        for org in organisms:
            cr = org.radius * (0.4 + 0.6 * max(0.0, min(1.0, org.energy / 3.0)))
            if cr >= lod_near / min_dim:
                org._lod_tier = 2
            elif cr >= lod_far / min_dim:
                org._lod_tier = 1
            else:
                org._lod_tier = 0

    def _compute_lod_tiers_render(
        self, rects: list[tuple[float, float, float, float]]
    ) -> list[int]:
        """Compute LOD tiers from rendered territory size for shader selection.

        Returns:
            List of LOD tiers (0=far, 1=mid, 2=near) for each rectangle
        """
        if not self._config_get("enable_adaptive_lod", False, bool):
            return [2] * len(rects)

        lod_near = self._config_get("lod_near_px", 32.0, float)
        lod_far = self._config_get("lod_far_px", 16.0, float)

        lod_tiers = []
        for _x0, _y0, w, h in rects:
            half = min(w, h) / 2.0
            if half >= lod_near:
                lod_tiers.append(2)
            elif half >= lod_far:
                lod_tiers.append(1)
            else:
                lod_tiers.append(0)
        return lod_tiers

    def _apply_frustum_culling(self, orgs: list, rects: list) -> tuple[list, list]:
        """Apply frustum/visibility culling to organism list.

        Returns:
            Tuple of (visible_orgs, visible_rects)
        """
        frustum = getattr(self, "frustum", None)
        if frustum is None:
            return orgs, rects

        try:
            frustum.set_mvp(
                [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ]
            )
        except (AttributeError, TypeError, ValueError, GL.error.GLError) as e:
            self._logger.debug("Frustum MVP setup failed: %s", e)
            return orgs, rects

        visible_orgs = []
        visible_rects = []
        for org, rect in zip(orgs, rects, strict=True):
            if frustum.rect_visible(rect[0], rect[1], rect[2], rect[3]):
                visible_orgs.append(org)
                visible_rects.append(rect)

        return visible_orgs, visible_rects

    def _render_spatial(self, dt: float, W: int, H: int, default_fbo: int | None = None) -> bool:
        """Render the spatial ecosystem as territorial per-organism passes.

        Assumes the caller has already stepped the simulation (``eco.step``).

        Cost model: this mirrors the feedback (non-spatial) path, which also
        draws the active genome twice per frame -- once into the ping-pong
        feedback buffer for trail accumulation and once, fresh, to the screen.
        Spatial mode therefore runs each organism's shader twice per frame
        (feedback pass + display pass). The two passes are not redundant: the
        feedback pass accumulates into ``feedback.dst_fbo()`` while the display
        pass draws over the cleared screen, so their pixels legitimately differ.
        Per-organism programs are resolved once per frame and reused by both
        passes so only the GPU work is duplicated.
        """
        with self._perf_timer("render_spatial_total", log_threshold_ms=10.0):
            eco = self.ecosystem
            if eco is None:
                return False

            # The GTK-managed on-screen FBO must be captured by the caller *before*
            # any GL setup here rebinds the framebuffer to 0 (world_tex.init_gl /
            # feedback.resize both leave the binding at 0). Fall back to reading it
            # at entry if not supplied, but never infer it mid-render.
            if default_fbo is None:
                default_fbo = GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING)

            if hasattr(eco, "world_tex") and eco.world_tex.tex is None and self.gl_ready:
                try:
                    eco.world_tex.init_gl(self._fbo_pool)
                except (RuntimeError, MemoryError, GL.error.GLError) as e:
                    self._logger.warning("World texture init failed: %s", e)
                except Exception as e:
                    self._logger.warning("Unexpected error initializing world texture: %s", e)

            # Spec 14 (Adaptive LOD): assign LOD tiers before the simulation step
            self._compute_lod_tiers_sim(eco.organisms, W, H)

            # Feature 6: Multi-species extensions
            if self.multi_species is not None:
                try:
                    self.multi_species.step(dt, self.audio.audio)
                except (RuntimeError, AttributeError) as e:
                    self._logger.debug("Multi-species step failed: %s", e)
                except Exception as e:
                    self._logger.warning("Unexpected error in multi-species step: %s", e)
            if self._parasite_system is not None:
                try:
                    self._parasite_system.step(dt)
                except (RuntimeError, AttributeError) as e:
                    self._logger.debug("Parasite step failed: %s", e)
                except Exception as e:
                    self._logger.warning("Unexpected error in parasite step: %s", e)

            self._upload_resource_texture()
            self._upload_org_map_atlas()

            bass, mid, treb, _beat = self.audio.uvec()
            t = time.time() - self._start_time

            self.feedback.resize(W, H)

            orgs = eco.alive_organisms()
            mode = self._config_get("spatial_mode", "territories", str)
            blend = self._config_get("spatial_blend", "soft", str)
            rects = self._compute_spatial_layout(orgs, W, H)

            # Apply frustum culling
            orgs, rects = self._apply_frustum_culling(orgs, rects)

            # Recompute exact LOD from rendered territory size for shader selection
            lod_tiers = self._compute_lod_tiers_render(rects)

            GL.glBindVertexArray(self._vao)

            world_tex_id = getattr(getattr(eco, "world_tex", None), "tex", None) or 0
            world_tex2_id = getattr(getattr(eco, "world_tex", None), "tex2", None) or 0

            # Per-organism map atlas is bound on texture unit 3 inside
            # _draw_organism() itself, so no handle is needed here.

            # Resolve each organism's program once per frame. Both the feedback pass
            # and the display pass run the same per-organism shaders, and the lookup
            # (shader-cache key + LOD variant) is not free.
            programs = [
                self._get_eco_program(org, lod)
                for org, lod in zip(orgs, lod_tiers, strict=True)
            ]

            # Animation uniforms are identical for the feedback and screen
            # passes within a frame; evaluate them once per organism.
            anim_uniforms = {}
            for org in orgs:
                genome = getattr(org, "genome", None)
                if genome is not None and hasattr(genome, "get_animation_uniforms"):
                    try:
                        anim_uniforms[id(org)] = genome.get_animation_uniforms()
                    except Exception as e:
                        self._logger.debug("Animation uniforms failed for organism: %s", e)
            self._frame_anim_uniforms = anim_uniforms

            # Select blend mode based on spatial mode
            is_overlapping = mode in ("clouds", "flocks")

            # Feedback pass (accumulate world trails).
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.feedback.dst_fbo())
            GL.glEnable(GL.GL_SCISSOR_TEST)
            prev_tex = self.feedback.src_tex()

            # Write organism parameters into the persistent SSBO.
            org_ssbo = getattr(self, "_perf_org_ssbo", None)
            if org_ssbo is not None and org_ssbo.available:
                try:
                    self._write_org_ssbo(orgs, W, H)
                    org_ssbo.bind(binding=0)
                except (AttributeError, TypeError, ValueError, GL.error.GLError) as e:
                    self._logger.debug("SSBO write/bind failed: %s", e)

            # GPU timer queries for per-organism cost measurement.
            gpu_timer = getattr(self, "_perf_gpu_timer", None)
            timer_available = gpu_timer is not None and gpu_timer.available

            # Multi-draw indirect is intentionally disabled: each organism needs
            # its own program, viewport/scissor, uniforms and textures
            # (see _draw_organism), but an indirect batch binds a single program
            # and has no per-organism program selection. Re-enable only once the
            # shaders/SSBO support explicit per-organism indexing. The capability
            # probe (_perf_multi_draw) is still created so its stats stay available.
            use_indirect = False

            if not use_indirect:
                with self._perf_timer("spatial_feedback_pass"):
                    for org_idx, (org, rect, lod) in enumerate(
                        zip(orgs, rects, lod_tiers, strict=True)
                    ):
                        prog = programs[org_idx]
                        if prog is None:
                            continue
                        if timer_available:
                            gpu_timer.begin(org_idx)
                        self._draw_organism(
                            org,
                            prog,
                            prev_tex,
                            W,
                            H,
                            rect,
                            t,
                            bass,
                            mid,
                            treb,
                            world_tex=world_tex_id,
                            world_tex2=world_tex2_id,
                            lod_tier=lod,
                            spatial_mode=mode,
                            spatial_blend=blend,
                        )
                        if timer_available:
                            gpu_timer.end()
                    if timer_available:
                        gpu_timer.collect()

            GL.glDisable(GL.GL_SCISSOR_TEST)
            self.feedback.swap(default_fbo)

            # Screen pass - restore GTK's default framebuffer, not 0.
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, default_fbo)
            GL.glViewport(0, 0, W, H)
            GL.glClearColor(0.0, 0.0, 0.0, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)

            if is_overlapping:
                GL.glEnable(GL.GL_BLEND)
                if blend == "glow":
                    GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
                elif blend == "fluid":
                    GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
                else:  # soft
                    GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
                # Overlapping modes render all organisms without scissor so they blend together
                prev_tex = self.feedback.src_tex()
                with self._perf_timer("spatial_screen_pass"):
                    for org, rect, lod, prog in zip(
                        orgs, rects, lod_tiers, programs, strict=True
                    ):
                        if prog is None:
                            continue
                        self._draw_organism(
                            org,
                            prog,
                            prev_tex,
                            W,
                            H,
                            rect,
                            t,
                            bass,
                            mid,
                            treb,
                            world_tex=world_tex_id,
                            world_tex2=world_tex2_id,
                            lod_tier=lod,
                            spatial_mode=mode,
                            spatial_blend=blend,
                        )
                GL.glDisable(GL.GL_BLEND)
            else:
                GL.glEnable(GL.GL_SCISSOR_TEST)
                prev_tex = self.feedback.src_tex()
                with self._perf_timer("spatial_screen_pass"):
                    for org, rect, lod, prog in zip(
                        orgs, rects, lod_tiers, programs, strict=True
                    ):
                        if prog is None:
                            continue
                        self._draw_organism(
                            org,
                            prog,
                            prev_tex,
                            W,
                            H,
                            rect,
                            t,
                            bass,
                            mid,
                            treb,
                            world_tex=world_tex_id,
                            world_tex2=world_tex2_id,
                            lod_tier=lod,
                            spatial_mode=mode,
                            spatial_blend=blend,
                        )
                GL.glDisable(GL.GL_SCISSOR_TEST)

            # Draw vein connections for veins mode
            if mode == "veins":
                self._draw_vein_connections(
                    orgs, W, H, world_tex_id, world_tex2_id, t, bass, mid, treb
                )

            # Draw island water gaps
            if mode == "islands":
                self._draw_island_gaps(orgs, W, H, rects, t)

            GL.glBindVertexArray(0)
            GL.glUseProgram(0)
            self._cur_eco_prog = None
            self._prune_eco_programs()
            return True

    def _draw_vein_connections(self, orgs, W, H, world_tex, world_tex2, t, bass, mid, treb):
        """Draw vein connection lines between linked organisms."""
        if not orgs:
            return

        vein_prog = getattr(self, "_vein_prog", None)
        if vein_prog is None:
            vs = """
#version 330 core
layout(location = 0) in vec2 position;
void main(){ gl_Position = vec4(position, 0.0, 1.0); }
"""
            fs = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform float u_time;
uniform vec2 u_resolution;
uniform vec3 u_tint;
void main(){
    vec2 uv = v_uv;
    float pulse = 0.5 + 0.5 * sin(u_time * 3.0 + uv.x * 10.0);
    vec3 col = u_tint * (0.4 + 0.6 * pulse);
    col += vec3(0.1, 0.05, 0.2) * (1.0 - abs(uv.y - 0.5) * 2.0);
    fragColor = vec4(col, 0.6);
}
"""
            try:
                vein_prog = self._compile_program(vs, fs)
                self._vein_prog = vein_prog
                self._vein_loc = {
                    "time": GL.glGetUniformLocation(vein_prog, "u_time"),
                    "res": GL.glGetUniformLocation(vein_prog, "u_resolution"),
                    "tint": GL.glGetUniformLocation(vein_prog, "u_tint"),
                }
            except Exception as e:
                self._logger.debug(f"Vein program compile failed: {e}")
                return

        GL.glUseProgram(vein_prog)
        GL.glUniform1f(self._vein_loc["time"], t)
        GL.glUniform2f(self._vein_loc["res"], W, H)

        conn_pairs = [
            (i, j)
            for i, org in enumerate(orgs)
            for j in org._vein_connections
            if j < len(orgs) and i < j
        ]
        topo_key = tuple(sorted(conn_pairs))

        vein_list = []
        for org in orgs:
            if not org._vein_connections:
                continue
            x1, y1 = org.pos[0] * W, org.pos[1] * H
            tint = (1.0, 1.0, 1.0)
            if self.ecosystem and org.species in self.ecosystem.species:
                tint = self.ecosystem.species[org.species].color

            for conn_idx in org._vein_connections:
                if conn_idx >= len(orgs):
                    continue
                other = orgs[conn_idx]
                x2, y2 = other.pos[0] * W, other.pos[1] * H
                dx = x2 - x1
                dy = y2 - y1
                length = math.hypot(dx, dy) or 1e-3
                nx = -dy / length * 1.5
                ny = dx / length * 1.5
                vein_list.append(
                    (
                        tint,
                        array.array(
                            "f",
                            [
                                x1 + nx,
                                y1 + ny,
                                x1 - nx,
                                y1 - ny,
                                x2 + nx,
                                y2 + ny,
                                x1 - nx,
                                y1 - ny,
                                x2 + nx,
                                y2 + ny,
                                x2 - nx,
                                y2 - ny,
                            ],
                        ),
                    )
                )

        topo_changed = getattr(self, "_vein_topo_version", -1) != topo_key

        draw_groups = []
        vert_offset = 0
        for tint, verts in vein_list:
            count = len(verts) // 2
            if draw_groups and draw_groups[-1][2] == tint:
                prev_offset, prev_count, prev_tint = draw_groups[-1]
                draw_groups[-1] = (prev_offset, prev_count + count, prev_tint)
            else:
                draw_groups.append((vert_offset, count, tint))
            vert_offset += count

        if topo_changed:
            self._vein_topo_version = topo_key
            if not vein_list:
                if getattr(self, "_vein_vbo", None) is not None:
                    GL.glDeleteBuffers(1, [self._vein_vbo])
                    self._vein_vbo = None
                if getattr(self, "_vein_vao", None) is not None:
                    GL.glDeleteVertexArrays(1, [self._vein_vao])
                    self._vein_vao = None
                self._vein_draw_groups = []
                return

            flat = array.array("f")
            for _, verts in vein_list:
                flat.extend(verts)

            if self._vein_vbo is None:
                self._vein_vbo = GL.glGenBuffers(1)
            if self._vein_vao is None:
                self._vein_vao = GL.glGenVertexArrays(1)

            GL.glBindVertexArray(self._vein_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vein_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, len(flat) * 4, flat.tobytes(), GL.GL_DYNAMIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, GL.ctypes.c_void_p(0))
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

            self._vein_draw_groups = draw_groups
        else:
            if vein_list and getattr(self, "_vein_vbo", None) is not None:
                flat = array.array("f")
                for _, verts in vein_list:
                    flat.extend(verts)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vein_vbo)
                GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, len(flat) * 4, flat.tobytes())
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            elif not vein_list:
                return
            self._vein_draw_groups = draw_groups

        if not self._vein_draw_groups:
            return

        GL.glBindVertexArray(self._vein_vao)
        tint_loc = self._vein_loc.get("tint", -1)
        for vert_offset, count, tint in self._vein_draw_groups:
            if tint_loc >= 0:
                GL.glUniform3f(tint_loc, tint[0], tint[1], tint[2])
            GL.glDrawArrays(GL.GL_TRIANGLES, vert_offset, count)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)

    def _draw_island_gaps(self, orgs, W, H, rects, t):
        """Draw water gaps between islands."""
        if not orgs or len(orgs) < 2:
            return

        # Use a simple full-screen quad with shader for water gaps
        gap_prog = getattr(self, "_gap_prog", None)
        if gap_prog is None:
            gap_prog = self._compile_program(
                self.VERTEX_SHADER,
                """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform float u_time;
uniform vec2 u_resolution;
uniform vec2 u_island_centers[12];
uniform float u_island_radii[12];
uniform int u_island_count;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    float dmin = 1.0;
    for (int i = 0; i < 12; i++) {
        if (i >= u_island_count) break;
        float d = length(uv - u_island_centers[i]);
        dmin = min(dmin, d);
    }
    float water = smoothstep(0.0, 0.02, dmin);
    float wave = 0.02 * sin(uv.x * 30.0 + u_time * 2.0) * sin(uv.y * 20.0 + u_time * 1.5);
    water = max(water, wave);
    fragColor = vec4(0.0, 0.1, 0.3, (1.0 - water) * 0.5);
}
""",
            )
            self._gap_prog = gap_prog
            self._gap_loc = {
                "previous_frame": GL.glGetUniformLocation(gap_prog, "previous_frame"),
                "time": GL.glGetUniformLocation(gap_prog, "u_time"),
                "res": GL.glGetUniformLocation(gap_prog, "u_resolution"),
                "centers": GL.glGetUniformLocation(gap_prog, "u_island_centers"),
                "radii": GL.glGetUniformLocation(gap_prog, "u_island_radii"),
                "count": GL.glGetUniformLocation(gap_prog, "u_island_count"),
            }

        if gap_prog is None:
            return

        # Collect island centers from organisms
        island_centers = {}
        for o in orgs:
            cid = getattr(o, "_group_id", 0)
            if cid not in island_centers:
                island_centers[cid] = (o._group_center[0], o._group_center[1])

        centers = list(island_centers.values())[:12]
        c_arr = []
        r_arr = []
        for cx, cy in centers:
            c_arr.extend([cx, cy])
            r_arr.append(0.08)

        GL.glUseProgram(gap_prog)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.feedback.src_tex())
        gl = self._gap_loc
        if gl["previous_frame"] >= 0:
            GL.glUniform1i(gl["previous_frame"], 0)
        if gl["time"] >= 0:
            GL.glUniform1f(gl["time"], t)
        if gl["res"] >= 0:
            GL.glUniform2f(gl["res"], W, H)

        loc_c = gl["centers"]
        if loc_c >= 0 and c_arr:
            GL.glUniform2fv(loc_c, len(centers), array.array("f", c_arr))
        loc_r = gl["radii"]
        if loc_r >= 0 and r_arr:
            GL.glUniform1fv(loc_r, len(r_arr), array.array("f", r_arr))
        loc_n = gl["count"]
        if loc_n >= 0:
            GL.glUniform1i(loc_n, len(centers))

        GL.glBindVertexArray(self._vao)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glDisable(GL.GL_BLEND)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)

    def toggle_spatial_ecosystem(self) -> None:
        """Toggle the spatial ecosystem renderer on/off."""
        if self.ecosystem is None and not self._config.enable_spatial_ecosystem:
            try:
                self.ecosystem = EnhancedSpatialEcosystem(self._config)
                self._config.enable_spatial_ecosystem = True
            except Exception as e:
                self._logger.error(f"Could not start spatial ecosystem: {e}")
                return
        if self._spatial_active is False and self.gl_ready:
            try:
                self._init_resource_texture()
                if hasattr(self.ecosystem, "world_tex") and self.ecosystem.world_tex.tex is None:
                    self.ecosystem.world_tex.init_gl(self._fbo_pool)
            except Exception as e:
                self._logger.warning(f"Resource texture lazy-init skipped: {e}")
        self._spatial_active = not self._spatial_active
        self._logger.info(f"Spatial ecosystem {'on' if self._spatial_active else 'off'}")
        self.queue_render_once()

    def toggle_emergent_camera(self) -> None:
        if self.camera_population is None and not self._config.enable_emergent_camera:
            try:
                from evo_visualizer.camera import CameraPopulation

                self.camera_population = CameraPopulation(size=self._config.camera_population_size)
                self._config.enable_emergent_camera = True
            except Exception as e:
                self._logger.error(f"Could not start emergent camera: {e}")
                return
        self._config.enable_emergent_camera = not self._config.enable_emergent_camera
        self._logger.info(
            f"Emergent camera {'on' if self._config.enable_emergent_camera else 'off'}"
        )
        self.queue_render_once()

