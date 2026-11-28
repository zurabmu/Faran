import type { Dots, Frame, Lines, Point, Rendering } from "@engine";

/**
 * Returns `end` with each point moved back `1 - fraction` of the way to its point in `start`. A
 * rendering keeps the points of `end` where `start` has no rendering of the same name and kind with
 * as many strips and points.
 */
export function interpolateFrames(start: Frame, end: Frame, fraction: number): Frame {
    const starts = new Map(start.renderings.map((rendering) => [rendering.name, rendering]));
    const renderings = end.renderings.map((rendering) => interpolateRendering(starts.get(rendering.name) ?? rendering, rendering, fraction));
    return { ...end, renderings };
}

function interpolateRendering(start: Rendering, end: Rendering, fraction: number): Rendering {
    if (end.kind === "dots") return start.kind === "dots" ? interpolateDots(start, end, fraction) : end;
    return start.kind === "lines" ? interpolateLines(start, end, fraction) : end;
}

function interpolateDots(start: Dots, end: Dots, fraction: number): Dots {
    return { ...end, positions: interpolatePoints(start.positions, end.positions, fraction) };
}

function interpolateLines(start: Lines, end: Lines, fraction: number): Lines {
    const hasSameStrips = start.strips.length === end.strips.length;
    if (!hasSameStrips) return end;
    return { ...end, strips: end.strips.map((strip, index) => interpolatePoints(start.strips[index] as readonly Point[], strip, fraction)) };
}

function interpolatePoints(start: readonly Point[], end: readonly Point[], fraction: number): readonly Point[] {
    const hasSamePoints = start.length === end.length;
    if (!hasSamePoints) return end;
    return end.map((point, index) => interpolatePoint(start[index] as Point, point, fraction));
}

function interpolatePoint([x, y]: Point, [endX, endY]: Point, fraction: number): Point {
    return [x + (endX - x) * fraction, y + (endY - y) * fraction];
}
