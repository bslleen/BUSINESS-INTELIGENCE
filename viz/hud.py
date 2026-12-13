"""Side panel (clock, speed, counters, flights, legend, controls) and the debug overlay."""

from __future__ import annotations

import pygame

from .interpolate import Frame, Scene
from .render import (AMBER, BORDER, FLIGHT, GOLD, GREEN, MUTED, PAX_QUEUE, PAX_WALK, RED, TEXT, TITLE,
                     aa_circle, blit_text, hexblend, small_caps)


def fmt_clock(t: float) -> str:
    t = max(int(t), 0)
    return f"T+{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


class Hud:
    def __init__(self, scene: Scene, fonts, labels: dict):
        self.scene, self.fonts, self.L = scene, fonts, labels
        self.rect = scene.layout.zones["hud"]
        self.first_last = scene.first_last_bag()
        self.targets = scene.trace.meta["config"]["targets"]

    def draw(self, surf, fr: Frame, speed: float, paused: bool):
        L, f = self.L, self.fonts
        x0, y = self.rect.x + 16, self.rect.y + 14
        w = self.rect.w - 32
        blit_text(surf, f, L["title"], (x0, y), 17, TEXT, bold=True)
        y += 24
        meta = self.scene.trace.meta
        blit_text(surf, f, f"{meta['scenario']} · seed {meta['seed']}", (x0, y), 12, MUTED)
        y += 26

        small_caps(surf, f, L["clock"], (x0, y))
        y += 18
        blit_text(surf, f, fmt_clock(fr.t), (x0, y), 26, TEXT, bold=True)
        y += 34
        bar = pygame.Rect(x0, y, w, 4)
        pygame.draw.rect(surf, BORDER, bar, border_radius=2)
        done = bar.copy()
        done.width = int(w * min(fr.t / max(self.scene.end_time, 1), 1))
        pygame.draw.rect(surf, FLIGHT[0], done, border_radius=2)
        y += 12
        speed_txt = f"{L['speed']} ×{speed:g}"
        blit_text(surf, f, speed_txt, (x0, y), 13, TEXT)
        if paused:
            blit_text(surf, f, L["paused"], (x0 + w, y), 13, AMBER, bold=True, anchor="topright")
        y += 30

        small_caps(surf, f, L["passengers"], (x0, y))
        y += 18
        pc = fr.counters["pax"]
        for key in ("deplaned", "in_passport", "walking", "waiting", "exited"):
            blit_text(surf, f, L[key], (x0, y), 13, MUTED)
            blit_text(surf, f, str(pc[key]), (x0 + w, y), 13, TEXT, bold=True, anchor="topright")
            y += 18
        y += 10
        small_caps(surf, f, L["bags"], (x0, y))
        y += 18
        bc = fr.counters["bags"]
        for key in ("in_hold", "on_carts", "on_belt", "picked"):
            blit_text(surf, f, L[key], (x0, y), 13, MUTED)
            blit_text(surf, f, str(bc[key]), (x0 + w, y), 13, TEXT, bold=True, anchor="topright")
            y += 18
        y += 10

        small_caps(surf, f, L["flights"], (x0, y))
        y += 18
        for fi, fl in enumerate(self.scene.flights):
            aa_circle(surf, x0 + 5, y + 8, 5, FLIGHT[fi % 4])
            blit_text(surf, f, f"{fl['id']} · {fl['aircraft']} · {fl['n_pax']} pax", (x0 + 16, y), 13, TEXT)
            y += 18
            first, last = self.first_last[fi]
            on = self.scene.f_on_blocks[fi]
            for label, tt, target in ((L["first_bag"], first, self.targets["first_bag_min"]),
                                      (L["last_bag"], last, self.targets["last_bag_min"])):
                if fr.t >= tt:
                    mins = (tt - on) / 60
                    col = GREEN if mins <= target else RED
                    txt = f"{mins:.1f} min (≤ {target:g})"
                else:
                    col, txt = MUTED, "—"
                blit_text(surf, f, label, (x0 + 16, y), 12, MUTED)
                blit_text(surf, f, txt, (x0 + w, y), 12, col, anchor="topright")
                y += 16
            y += 4
        y += 8

        small_caps(surf, f, L["legend"], (x0, y))
        y += 20
        items = [(PAX_WALK, L["lg_walking"], "c"), (PAX_QUEUE, L["lg_queue"], "c"),
                 (None, L["lg_waiting"], "g"), (GREEN, L["lg_leaving"], "c"),
                 (FLIGHT[0], L["lg_bag"], "b"), (GOLD, L["lg_priority"], "p"),
                 (GOLD, L["lg_staff"], "s"), (RED, L["lg_blocked"], "s")]
        for col, text, kind in items:
            cx, cy = x0 + 8, y + 8
            if kind == "c":
                aa_circle(surf, cx, cy, 4, col)
            elif kind == "g":
                for k in range(5):
                    aa_circle(surf, cx - 6 + k * 4, cy, 3, hexblend(AMBER, RED, k / 4))
            elif kind == "s":
                aa_circle(surf, cx, cy, 3 if col == GOLD else 4, col)
            elif kind == "b":
                pygame.draw.rect(surf, col, pygame.Rect(cx - 4, cy - 3, 8, 6))
            else:
                pygame.draw.rect(surf, FLIGHT[1], pygame.Rect(cx - 4, cy - 3, 8, 6))
                pygame.draw.rect(surf, GOLD, pygame.Rect(cx - 5, cy - 4, 10, 8), 1)
            blit_text(surf, f, text, (x0 + 28, y), 12, TITLE)
            y += 19

        # controls, wrapped at the bottom of the panel
        words = L["controls"].split(" · ")
        yb = self.rect.bottom - 14 - 16 * len(words)
        for line in words:
            blit_text(surf, f, line, (x0, yb), 11, MUTED)
            yb += 16

    def draw_debug(self, surf, fr: Frame, fps: float, frame_ms: float):
        f = self.fonts
        lines = [f"{self.L['fps']}: {fps:5.1f}   ({frame_ms:4.1f} ms / frame)",
                 f"t = {fr.t:8.1f} s   pax drawn {len(fr.pax)}   bags {len(fr.bags)}   carts {len(fr.carts)}",
                 f"mouse {pygame.mouse.get_pos()}"]
        box = pygame.Rect(24, 856 - 18 * len(lines), 520, 18 * len(lines) + 12)
        s = pygame.Surface(box.size, pygame.SRCALPHA)
        s.fill((0, 0, 0, 170))
        surf.blit(s, box.topleft)
        for k, line in enumerate(lines):
            blit_text(surf, f, line, (box.x + 10, box.y + 6 + 18 * k), 13, (190, 242, 100))
        # grid every 100 px
        for x in range(0, surf.get_width(), 100):
            pygame.draw.line(surf, (60, 60, 90), (x, 0), (x, surf.get_height()), 1)
        for y in range(0, surf.get_height(), 100):
            pygame.draw.line(surf, (60, 60, 90), (0, y), (surf.get_width(), y), 1)
