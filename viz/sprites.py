"""Small vector icons: person, suitcase, tractor, wagon, aircraft, signs.

Each icon is drawn once, four times too large, then reduced: smooth edges at no
cost per frame. ``Sprites`` keeps the results (size, colour, angle).
"""

from __future__ import annotations

import math

import pygame

SS = 4                       # oversampling
INK = (30, 41, 59)
WHITE = (255, 255, 255)
GOLD = (250, 204, 21)
BAG_EDGE = (24, 20, 24)


def mix(a, b, u):
    u = min(max(u, 0.0), 1.0)
    return tuple(int(a[i] + (b[i] - a[i]) * u) for i in range(3))


class Pen:
    """Draws in icon units on an oversampled transparent surface, origin at the centre."""

    def __init__(self, w: float, h: float, k: float = 1.0):
        self.w, self.h, self.z = w, h, SS * k
        self.size = (max(round(w * k), 1), max(round(h * k), 1))
        self.surf = pygame.Surface((self.size[0] * SS, self.size[1] * SS), pygame.SRCALPHA)

    def xy(self, x, y):
        return (self.surf.get_width() / 2 + x * self.z, self.surf.get_height() / 2 + y * self.z)

    def rect(self, color, x, y, w, h, r=0.0, width=0.0):
        box = pygame.Rect(*self.xy(x, y), w * self.z, h * self.z)
        pygame.draw.rect(self.surf, color, box, max(round(width * self.z), 1) if width else 0, border_radius=round(r * self.z))

    def circle(self, color, x, y, r, width=0.0):
        pygame.draw.circle(self.surf, color, self.xy(x, y), r * self.z, max(round(width * self.z), 1) if width else 0)

    def ellipse(self, color, x, y, w, h):
        pygame.draw.ellipse(self.surf, color, pygame.Rect(*self.xy(x, y), w * self.z, h * self.z))

    def poly(self, color, pts):
        pygame.draw.polygon(self.surf, color, [self.xy(*p) for p in pts])

    def line(self, color, a, b, width):
        pygame.draw.line(self.surf, color, self.xy(*a), self.xy(*b), max(round(width * self.z), 1))

    def done(self) -> pygame.Surface:
        return pygame.transform.smoothscale(self.surf, self.size)


class Sprites:
    def __init__(self, k: float):
        self.k = k
        self._cache: dict = {}

    def _get(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    # ---- people ---------------------------------------------------------

    def person(self, color, vest: bool = False) -> pygame.Surface:
        """Head and shoulders, with a white outline so that each person stands out in a crowd."""
        def make():
            p = Pen(30, 34, self.k)
            for grow, col in ((2.2, WHITE), (0.0, color)):
                p.rect(col, -10 - grow, -1 - grow, 20 + 2 * grow, 14 + 2 * grow, 7 + grow)
                p.rect(col, -10 - grow, 5, 20 + 2 * grow, 8 + grow, 2)
                p.circle(col, 0, -7.5, 6 + grow)
            p.circle(mix(color, (0, 0, 0), 0.28), 0, -7.5, 6, 1.3)
            if vest:                                                          # staff: helmet and reflective stripes
                p.rect(WHITE, -6.5, 0, 2.6, 13)
                p.rect(WHITE, 4, 0, 2.6, 13)
                p.rect(GOLD, -7, -14, 14, 6, 3)
            return p.done()
        return self._get(("person", color, vest), make)

    # ---- bags -----------------------------------------------------------

    def suitcase(self, color, priority: bool, angle: float = 0.0, pulled: bool = False, small: bool = False) -> pygame.Surface:
        """Handle and body, bright with a dark outline; a white band on priority bags."""
        step = round(math.degrees(angle) / 4) % 90

        def make():
            p = Pen(38, 56, self.k * (0.78 if small else 1))
            dark = mix(color, (60, 20, 0), 0.42)
            if pulled:                                                        # telescopic handle
                p.line(BAG_EDGE, (-5, -12), (-5, -26), 2.4)
                p.line(BAG_EDGE, (5, -12), (5, -26), 2.4)
                p.line(BAG_EDGE, (-7, -26), (7, -26), 3.4)
            else:
                p.rect(BAG_EDGE, -7, -19.5, 14, 11, 4, 3.2)
            for x in (-8, 4):                                                 # wheels
                p.rect(BAG_EDGE, x, 13, 4.5, 5, 1.5)
            p.rect(BAG_EDGE, -13.5, -13.5, 27, 29, 6)
            p.rect(color, -11, -11, 22, 24, 4)
            p.rect(mix(color, WHITE, 0.45), -11, -11, 22, 4, 3)               # light on the top edge
            p.rect(dark, -6.2, -8, 2.4, 19, 1)
            p.rect(dark, 3.8, -8, 2.4, 19, 1)
            if priority:
                p.rect(WHITE, -11, -1.5, 22, 5.5)
            img = p.done()
            return pygame.transform.rotozoom(img, -step * 4, 1) if step else img
        return self._get(("bag", color, priority, step, pulled, small), make)

    # ---- carts ----------------------------------------------------------

    def tractor(self, color, angle: float) -> pygame.Surface:
        step = round(math.degrees(angle) / 3) % 120

        def make():
            p = Pen(46, 34, self.k * 1.28)
            for x in (-12, 8):
                for y in (-13, 8):
                    p.rect((15, 18, 24), x - 3, y, 10, 5, 2)
            p.rect((250, 204, 21), -17, -10, 34, 20, 4)                       # airport yellow
            p.rect((202, 138, 4), 4, -8, 11, 16, 3)                           # bonnet
            p.rect(INK, -12, -7, 12, 14, 3)
            p.circle(color, -6, 0, 4.6)                                       # driver, in the colour of the flight
            p.circle((255, 250, 200), 16, -6, 2)
            p.circle((255, 250, 200), 16, 6, 2)
            return pygame.transform.rotozoom(p.done(), -step * 3, 1)
        return self._get(("tractor", color, step), make)

    def wagon(self, color, angle: float) -> pygame.Surface:
        step = round(math.degrees(angle) / 3) % 120

        def make():
            p = Pen(54, 40, self.k * 1.5)
            p.line((200, 206, 214), (18, 0), (27, 0), 2.6)                    # tow bar
            for x in (-14, 10):
                for y in (-17, 13):
                    p.rect((15, 18, 24), x - 4, y, 9, 4, 2)
            p.rect((226, 232, 240), -20, -14, 40, 28, 3)
            p.rect((100, 116, 139), -18, -12, 36, 24, 2)
            p.rect(color, -20, -14, 40, 28, 3, 2.4)
            return pygame.transform.rotozoom(p.done(), -step * 3, 1)
        return self._get(("wagon", color, step), make)

    # ---- aircraft (nose to the left, or to the right when flipped) --------

    def aircraft(self, length: float, span: float, body: float, color, flip: bool, hold_open: bool) -> pygame.Surface:
        def make():
            p = Pen(length + 20, span + 20)
            n, t, b = -length / 2, length / 2, body / 2
            at = lambda f: n + f * length
            metal, shade, line = (236, 240, 245), (203, 211, 222), (120, 134, 154)
            for s in (-1, 1):
                wing = [(at(.34), s * b * .6), (at(.53), s * span / 2), (at(.60), s * span / 2), (at(.56), s * b * .6)]
                p.poly(line, [(x + dx, y) for (x, y), dx in zip(wing, (-2, -2, 2, 2))])
                p.poly(shade, wing)
                p.poly(metal, [(at(.36), s * b * .6), (at(.54), s * span / 2 * .98), (at(.56), s * span / 2 * .98), (at(.45), s * b * .6)])
                tail = [(at(.86), s * b * .3), (at(.95), s * span * .19), (at(.995), s * span * .19), (at(.96), s * b * .3)]
                p.poly(line, [(x + dx, y * 1.02) for (x, y), dx in zip(tail, (-2, -2, 2, 2))])
                p.poly(mix(color, WHITE, 0.25), tail)
                ew, ey = length * .12, s * span * .235                        # engines
                p.rect(line, at(.36), ey - body * .17, ew, body * .34, body * .16)
                p.rect(color, at(.36), ey - body * .17, ew * .32, body * .34, body * .12)
            p.ellipse(line, n - 1.5, -b - 1.5, length * .40 + 3, body + 3)
            p.poly(line, [(at(.18), -b - 1.5), (at(.70), -b - 1.5), (t, -b * .22), (t, b * .22), (at(.70), b + 1.5), (at(.18), b + 1.5)])
            p.ellipse(WHITE, n, -b, length * .40, body)
            p.poly(WHITE, [(at(.18), -b), (at(.70), -b), (t - 2, -b * .18), (t - 2, b * .18), (at(.70), b), (at(.18), b)])
            p.poly(shade, [(at(.18), b * .55), (at(.70), b * .55), (t - 2, b * .05), (t - 2, b * .18), (at(.70), b), (at(.18), b)])
            p.poly((51, 65, 85), [(at(.035), -b * .34), (at(.075), -b * .58), (at(.085), -b * .1), (at(.085), b * .1),
                                  (at(.075), b * .58), (at(.035), b * .34)])  # cockpit
            for f in range(20):                                               # windows
                x = at(.20 + f * .0255)
                for s in (-1, 1):
                    p.rect((71, 105, 148), x, s * b * .70 - 1.6, length * .010, 3.2, 1)
            p.poly(color, [(at(.80), -2.5), (at(.97), -5), (at(1.0), -5), (at(1.0), 5), (at(.97), 5), (at(.80), 2.5)])  # fin
            p.rect(color, at(.12), -b * .2, length * .62, b * .4, 2)           # livery stripe
            x = at(.73)
            p.rect((15, 23, 42) if hold_open else line, x - 11, b - 8, 22, 9, 2)
            img = p.done()
            return pygame.transform.flip(img, True, False) if flip else img
        return self._get(("aircraft", length, color, flip, hold_open), make)
