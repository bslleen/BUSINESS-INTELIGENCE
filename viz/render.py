"""Drawing (pygame). Static parts are drawn once on a background surface; moving
entities are drawn every frame with anti-aliased shapes (pygame.gfxdraw)."""

from __future__ import annotations

import math

import pygame
import pygame.gfxdraw as gfx

from .interpolate import Frame, Scene
from .labels import labels

# Dark theme (PLAN.md §6.2)
BG = (15, 23, 42)
PANEL = (20, 29, 50)
BORDER = (41, 55, 82)
TITLE = (148, 163, 184)
TEXT = (226, 232, 240)
MUTED = (120, 136, 160)
ROAD = (36, 46, 68)
ROAD_LINE = (70, 84, 110)
BELT = (58, 70, 94)
BELT_DASH = (92, 108, 138)
FLIGHT = [(51, 140, 237), (231, 102, 36), (0, 168, 136), (226, 77, 139)]
GOLD = (250, 204, 21)
PAX_WALK = (203, 213, 225)
PAX_QUEUE = (96, 165, 250)
AMBER = (245, 158, 11)
RED = (239, 68, 68)
GREEN = (34, 197, 94)
AIRCRAFT = (51, 65, 92)
AIRCRAFT_EDGE = (120, 136, 160)


def hexblend(a, b, u):
    u = min(max(u, 0.0), 1.0)
    return tuple(int(a[i] + (b[i] - a[i]) * u) for i in range(3))


class Fonts:
    def __init__(self):
        self._cache = {}
        self._text = {}

    def get(self, size: int, bold: bool = False) -> pygame.font.Font:
        key = (size, bold)
        if key not in self._cache:
            f = pygame.font.SysFont("helveticaneue,helvetica,arial", size, bold=bold)
            self._cache[key] = f
        return self._cache[key]

    def render(self, text: str, size: int, color, bold: bool = False) -> pygame.Surface:
        key = (text, size, color, bold)
        if key not in self._text:
            if len(self._text) > 4000:
                self._text.clear()
            self._text[key] = self.get(size, bold).render(text, True, color)
        return self._text[key]


def blit_text(surf, fonts, text, pos, size=13, color=TEXT, bold=False, anchor="topleft"):
    img = fonts.render(text, size, color, bold)
    rect = img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
    surf.blit(img, rect)
    return rect


def small_caps(surf, fonts, text, pos, color=TITLE):
    """Zone titles: upper case, small, letter-spaced."""
    x, y = pos
    for ch in text.upper():
        img = fonts.render(ch, 12, color, True)
        surf.blit(img, (x, y))
        x += img.get_width() + 1.4
    return x


def aa_circle(surf, x, y, r, color, alpha=255):
    x, y = int(round(x)), int(round(y))
    c = (*color, int(alpha)) if alpha < 255 else color
    gfx.filled_circle(surf, x, y, r, c)
    gfx.aacircle(surf, x, y, r, c)


def rotated_rect(cx, cy, w, h, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    pts = []
    for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        pts.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return pts


def aa_polygon(surf, pts, color):
    gfx.filled_polygon(surf, pts, color)
    gfx.aapolygon(surf, pts, color)


class Renderer:
    def __init__(self, scene: Scene, size=(1600, 900)):
        self.scene = scene
        self.L = labels(scene.lang)
        self.fonts = Fonts()
        self.size = size
        self.background = self._draw_background()

    # ------------------------------------------------------------------ static

    def _panel(self, surf, rect, title):
        r = pygame.Rect(rect.tuple())
        pygame.draw.rect(surf, PANEL, r, border_radius=12)
        pygame.draw.rect(surf, BORDER, r, width=1, border_radius=12)
        if title:
            small_caps(surf, self.fonts, title, (r.x + 14, r.y + 10))

    def _draw_background(self) -> pygame.Surface:
        L, lay, f = self.L, self.scene.layout, self.fonts
        surf = pygame.Surface(self.size)
        surf.fill(BG)
        z = lay.zones
        self._panel(surf, z["apron"], L["apron"])
        self._panel(surf, z["road"], L["road"])
        self._panel(surf, z["passport"], L["passport"])
        self._panel(surf, z["hall"], L["hall"])
        self._panel(surf, z["hud"], "")

        # passenger walkway (aircraft doors -> terminal), dotted
        y = lay.walkway_y
        for x in range(int(z["apron"].x + 20), int(z["passport"].x + 4), 10):
            pygame.draw.line(surf, ROAD_LINE, (x, y), (x + 4, y), 1)
        blit_text(surf, f, L["walkway"], (z["road"].x + 12, y + 6), 11, MUTED)

        # stands: markings and labels
        for fl in self.scene.flights:
            st = lay.stand[fl["id"]]
            cx, cy = st["center"]
            s = st["scale"]
            pygame.draw.rect(surf, ROAD, pygame.Rect(cx - 112 * s, cy - 140 * s, 224 * s, 285 * s), 1,
                             border_radius=8)
            blit_text(surf, f, L["stand"].format(flight=fl["id"]) + f" · {fl['aircraft']}",
                      (cx, cy - 140 * s - 4), 12, MUTED, anchor="midbottom")
            for (x, yy) in st["carts"]:
                pygame.draw.rect(surf, ROAD, pygame.Rect(x - 30, yy - 12, 52, 24), 1, border_radius=4)

        # cart roads
        for path in lay.road.values():
            pts = [tuple(p) for p in path.p]
            pygame.draw.lines(surf, ROAD, False, pts, 16)
        for path in lay.road.values():
            pts = [tuple(p) for p in path.p]
            for i in range(0, len(pts) - 1, 3):
                pygame.draw.line(surf, ROAD_LINE, pts[i], pts[i + 1], 1)

        # passport booths
        for k, (bx, by) in enumerate(lay.booth_desk):
            r = pygame.Rect(bx - 9, by - 11, 26, 22)
            pygame.draw.rect(surf, (44, 58, 88), r, border_radius=4)
            pygame.draw.rect(surf, BORDER, r, 1, border_radius=4)
            blit_text(surf, f, f"{k + 1}", (bx + 4, by), 11, TITLE, anchor="center")
        blit_text(surf, f, L["booth"] + "s" if self.scene.lang == "en" else "Guichets",
                  (lay.booth_desk[0][0] + 4, z["passport"].y + 30), 11, MUTED, anchor="center")

        # hall: dock, exit, belts
        dx, dy = lay.dock
        n_c = self.scene.trace.meta["config"]["carts"]["count"]
        n_f = len(self.scene.flights)
        pygame.draw.rect(surf, ROAD, pygame.Rect(dx - 8, dy - 30 * (n_c - 1) - 18, 34 + 30 * n_f, 30 * n_c + 8),
                         border_radius=6)
        blit_text(surf, f, L["dock"], (dx - 8, dy + 30), 11, MUTED)
        ex, ey = lay.exit_door
        pygame.draw.rect(surf, (22, 101, 52), pygame.Rect(ex - 6, ey - 24, 8, 48), border_radius=3)
        blit_text(surf, f, L["exit"], (ex - 12, ey - 30), 12, (134, 239, 172), anchor="bottomright")
        hx, hy = lay.hall_entry
        pygame.draw.line(surf, ROAD_LINE, (hx - 16, hy - 6), (hx + 16, hy - 6), 2)
        for cid, st in lay.stadium.items():
            self._belt_base(surf, st)
            blit_text(surf, f, L["belt"].format(n=cid), (st.cx, st.cy - 28), 15, TEXT, bold=True, anchor="center")
            lx, ly = st.loading_point
            pygame.draw.polygon(surf, BELT_DASH, [(lx - 5, ly + 6), (lx + 5, ly + 6), (lx, ly - 4)])
        return surf

    def _belt_base(self, surf, st):
        pts = [st.at_distance(d)[:2] for d in [st.perimeter * k / 160 for k in range(161)]]
        pygame.draw.lines(surf, BELT, True, pts, 15)
        inner = [(x - (x - st.cx) * 0.0, y) for x, y in pts]
        pygame.draw.aalines(surf, BORDER, True, inner)

    # ------------------------------------------------------------------ dynamic

    def _aircraft(self, surf, fi, fr: Frame):
        fl = self.scene.flights[fi]
        st = self.scene.layout.stand[fl["id"]]
        cx, cy = st["center"]
        s = st["scale"]
        if not fr.flights_visible[fi]:
            t_on = self.scene.f_on_blocks[fi]
            mins = (t_on - fr.t) / 60
            txt = (f"{fl['id']} : arrivée dans {mins:.1f} min" if self.scene.lang == "fr"
                   else f"{fl['id']}: arrives in {mins:.1f} min")
            blit_text(surf, self.fonts, txt, (cx, cy), 13, MUTED, anchor="center")
            return
        fus = [(cx - 20 * s, cy - 105 * s), (cx - 10 * s, cy - 128 * s), (cx + 10 * s, cy - 128 * s),
               (cx + 20 * s, cy - 105 * s), (cx + 20 * s, cy + 105 * s), (cx + 6 * s, cy + 132 * s),
               (cx - 6 * s, cy + 132 * s), (cx - 20 * s, cy + 105 * s)]
        wings = [(cx - 20 * s, cy - 22 * s), (cx - 104 * s, cy + 22 * s), (cx - 104 * s, cy + 36 * s),
                 (cx - 20 * s, cy + 14 * s), (cx + 20 * s, cy + 14 * s), (cx + 104 * s, cy + 36 * s),
                 (cx + 104 * s, cy + 22 * s), (cx + 20 * s, cy - 22 * s)]
        tail = [(cx - 6 * s, cy + 100 * s), (cx - 44 * s, cy + 124 * s), (cx - 44 * s, cy + 132 * s),
                (cx + 44 * s, cy + 132 * s), (cx + 44 * s, cy + 124 * s), (cx + 6 * s, cy + 100 * s)]
        for poly in (wings, tail, fus):
            aa_polygon(surf, poly, AIRCRAFT)
            pygame.draw.aalines(surf, AIRCRAFT_EDGE, True, poly)
        aa_circle(surf, cx, cy - 118 * s, 3, FLIGHT[fi % 4])                      # nose light = flight colour
        # passenger door (front left) and hold door (aft right)
        px, py = st["pax_door"]
        pygame.draw.rect(surf, PAX_WALK, pygame.Rect(px - 3, py - 6, 4, 12), border_radius=1)
        hx, hy = st["hold_door"]
        col = AMBER if fr.holds_open[fi] else AIRCRAFT_EDGE
        pygame.draw.rect(surf, col, pygame.Rect(hx - 2, hy - 9, 7 if fr.holds_open[fi] else 3, 18), border_radius=2)
        left = fr.hold_left[fi]
        if left:
            blit_text(surf, self.fonts, f"{left}", (cx, cy + 62 * s), 13, TEXT, bold=True, anchor="center")
            blit_text(surf, self.fonts, self.L["in_hold"], (cx, cy + 76 * s), 10, MUTED, anchor="center")

    def _belt_motion(self, surf, t):
        for st in self.scene.layout.stadium.values():
            px_per_s = st.speed_mps / st.belt_length_m * st.perimeter
            period = 18.0
            off = (t * px_per_s) % period
            n = int(st.perimeter // period)
            for k in range(n):
                d = k * period + off
                x, y, ang, _ = st.at_distance(d)
                ca, sa = math.cos(ang + math.pi / 2), math.sin(ang + math.pi / 2)
                pygame.draw.line(surf, BELT_DASH, (x - 5 * ca, y - 5 * sa), (x + 5 * ca, y + 5 * sa), 1)

    def _cart(self, surf, c):
        col = FLIGHT[c.flight % 4]
        trailer = rotated_rect(c.x - 16 * math.cos(c.angle), c.y - 16 * math.sin(c.angle), 40, 22, c.angle)
        tractor = rotated_rect(c.x + 10 * math.cos(c.angle), c.y + 10 * math.sin(c.angle), 13, 15, c.angle)
        aa_polygon(surf, trailer, (48, 62, 90))
        pygame.draw.aalines(surf, col, True, trailer)
        aa_polygon(surf, tractor, col)
        if c.load:
            blit_text(surf, self.fonts, str(c.load), (c.x - 16 * math.cos(c.angle), c.y - 16 * math.sin(c.angle) - 18),
                      11, TEXT, bold=True, anchor="center")

    def _bag(self, surf, b):
        col = FLIGHT[b.flight % 4]
        if b.alpha < 1:
            col = hexblend(PANEL, col, b.alpha)
        pts = rotated_rect(b.x, b.y, 8, 6, b.angle)
        aa_polygon(surf, pts, col)
        if b.priority:
            pygame.draw.aalines(surf, GOLD, True, pts)

    def _pax(self, surf, p):
        if p.kind == "walk":
            col = PAX_WALK
        elif p.kind in ("queue", "booth"):
            col = PAX_QUEUE
        elif p.kind == "wait":
            col = hexblend(AMBER, RED, p.wait_s / 1200.0)
        else:
            col = hexblend(PANEL, GREEN, p.alpha)
        aa_circle(surf, p.x, p.y, 4, col)

    def draw(self, surf, fr: Frame):
        surf.blit(self.background, (0, 0))
        self._belt_motion(surf, fr.t)
        for fi in range(len(self.scene.flights)):
            self._aircraft(surf, fi, fr)
        for c in fr.carts:
            self._cart(surf, c)
        for x, y in fr.agents:
            aa_circle(surf, x, y, 3, GOLD)
        for x, y, blocked in fr.loaders:
            aa_circle(surf, x, y, 4, RED if blocked else GOLD)
        for b in fr.bags:
            self._bag(surf, b)
        for p in fr.pax:
            self._pax(surf, p)
        for fi, n in enumerate(fr.ground_waiting):
            if n:
                px, py = self.scene.layout.stand[self.scene.flights[fi]["id"]]["pile"]
                blit_text(surf, self.fonts, self.L["waiting_hall"].format(n=n), (px - 4, py + 56), 11, TITLE)
        for cid, n in fr.hall_waiting.items():
            if n:
                blit_text(surf, self.fonts, self.L["waiting_hall"].format(n=n),
                          self.scene.layout.hall_pile_label(cid), 11, TITLE, anchor="midtop")
        # belt occupancy bars, inside each loop
        for cid, st in self.scene.layout.stadium.items():
            cap = next(c["capacity_bags"] for c in self.scene.carousels if str(c["id"]) == cid)
            n = fr.belt_load.get(cid, 0)
            w = 70
            r = pygame.Rect(st.cx - w / 2, st.cy - 6, w, 8)
            pygame.draw.rect(surf, BELT, r, border_radius=4)
            fill = r.copy()
            fill.width = int(w * min(n / cap, 1.0))
            pygame.draw.rect(surf, RED if n >= cap else FLIGHT[0], fill, border_radius=4)
            blit_text(surf, self.fonts, f"{n} / {cap}", (st.cx, st.cy + 14), 12, TEXT, anchor="center")
            if n >= cap:
                blit_text(surf, self.fonts, self.L["belt_full"], (st.cx, st.cy + 30), 11, RED, anchor="center")
