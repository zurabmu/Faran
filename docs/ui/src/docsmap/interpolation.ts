import type { Dots, Frame, Lines, Point, Rendering } from "@engine";

export const interpolate = {
    /**
     * Returns `start` with each point moved `fraction` of the way to its point in `end`.
     */
    frames(start: Frame, end: Frame, fraction: number): Frame {
        const starts = new Map(start.renderings.map((rendering) => [rendering.name, rendering]));
        const renderings = end.renderings.map((rendering) => interpolate.rendering(starts.get(rendering.name) ?? rendering, rendering, fraction));
        return { ...end, renderings };
    },

    rendering(start: Rendering, end: Rendering, fraction: number): Rendering {
        if (end.kind === "dots") return start.kind === "dots" ? interpolate.dots(start, end, fraction) : end;
        return start.kind === "lines" ? interpolate.lines(start, end, fraction) : end;
    },

    dots(start: Dots, end: Dots, fraction: number): Dots {
        return { ...end, positions: interpolate.points(start.positions, end.positions, fraction) };
    },

    lines(start: Lines, end: Lines, fraction: number): Lines {
        const hasSameStrips = start.strips.length === end.strips.length;
        if (!hasSameStrips) return end;
        return { ...end, strips: end.strips.map((strip, index) => interpolate.points(start.strips[index] as readonly Point[], strip, fraction)) };
    },

    points(start: readonly Point[], end: readonly Point[], fraction: number): readonly Point[] {
        const hasSamePoints = start.length === end.length;
        if (!hasSamePoints) return end;
        return end.map((point, index) => interpolate.point(start[index] as Point, point, fraction));
    },

    point([x, y]: Point, [endX, endY]: Point, fraction: number): Point {
        return [x + (endX - x) * fraction, y + (endY - y) * fraction];
    },
};
