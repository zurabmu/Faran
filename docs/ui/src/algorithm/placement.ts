const MARGIN = 12;
const GAP = 6;
const TEXT_CLEARANCE = 24;
const NARROWEST_BESIDE = 240;
const NARROWING_ATTEMPTS = 3;

/**
 * A rectangle on the screen, in pixels from the top left of the viewport.
 */
export interface Box {
    readonly left: number;
    readonly top: number;
    readonly right: number;
    readonly bottom: number;
}

/**
 * Where a note goes, in pixels from the top left of the algorithm, and how wide it is.
 */
export interface NotePlacement {
    readonly left: number;
    readonly top: number;
    readonly width: number;
}

/**
 * What a note is placed by: the boxes of the algorithm, of the line and of its text, the
 * boxes of the texts of all shown lines, the width that the note takes on its own, the height
 * of the note at a given width, and the height of the viewport.
 */
export interface NoteSurroundings {
    readonly algorithm: Box;
    readonly line: Box;
    readonly text: Box;
    readonly texts: readonly Box[];
    readonly width: number;
    readonly heightAt: (width: number) => number;
    readonly viewportHeight: number;
}

/**
 * Places the note of a line at the right edge of the algorithm, level with the line, when the
 * note fits there without covering the text of any line, if necessary after narrowing it.
 * Otherwise, places the note below the line, or above the line when the note fits only there.
 */
export function notePlacement(surroundings: NoteSurroundings): NotePlacement {
    let width = widthWithin(surroundings);
    for (let attempt = 0; attempt < NARROWING_ATTEMPTS && width >= NARROWEST_BESIDE; attempt++) {
        const beside = besideLines(surroundings, width);
        if (beside.room >= width) return beside.placement;
        width = beside.room;
    }
    return belowOrAbove(surroundings);
}

function widthWithin({ algorithm, width }: NoteSurroundings): number {
    return Math.min(width, algorithm.right - algorithm.left - 2 * MARGIN);
}

function besideLines({ algorithm, line, texts, heightAt, viewportHeight }: NoteSurroundings, width: number): { placement: NotePlacement; room: number } {
    const height = heightAt(width);
    const top = levelWith(line, { height, viewportHeight });
    const textsBeside = texts.filter((text) => text.bottom > top && text.top < top + height);
    const textEnd = Math.max(algorithm.left, ...textsBeside.map((text) => text.right));
    const room = algorithm.right - MARGIN - (textEnd + TEXT_CLEARANCE);
    return { placement: { left: algorithm.right - algorithm.left - MARGIN - width, top: top - algorithm.top, width }, room };
}

function levelWith(line: Box, { height, viewportHeight }: { height: number; viewportHeight: number }): number {
    const overflow = line.top + height - (viewportHeight - MARGIN);
    const lineHeight = line.bottom - line.top;
    return overflow > 0 ? line.top - Math.min(overflow, Math.max(0, height - lineHeight)) : line.top;
}

function belowOrAbove(surroundings: NoteSurroundings): NotePlacement {
    const { algorithm, line, text, heightAt, viewportHeight } = surroundings;
    const fitted = widthWithin(surroundings);
    const height = heightAt(fitted);
    const fitsBelow = line.bottom + GAP + height <= viewportHeight - MARGIN;
    const fitsAbove = line.top - GAP - height >= MARGIN;
    const top = !fitsBelow && fitsAbove ? line.top - GAP - height : line.bottom + GAP;
    const left = Math.max(MARGIN, Math.min(text.left - algorithm.left, algorithm.right - algorithm.left - MARGIN - fitted));
    return { left, top: top - algorithm.top, width: fitted };
}
