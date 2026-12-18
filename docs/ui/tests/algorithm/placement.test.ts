import { describe, expect, it } from "vitest";
import { type Box, type NoteSurroundings, notePlacement } from "@/algorithm/placement";

describe("note placement", () => {
    it("places the note level with its line, right of the texts beside it", () => {
        const surroundings = around({ line: box({ top: 100, bottom: 130, right: 300 }), texts: [box({ top: 100, bottom: 130, right: 300 })], width: 350, height: 200, viewportHeight: 1000 });

        const placement = notePlacement(surroundings);

        expect(placement.top).toBe(100);
        expect(placement.left).toBeGreaterThan(300);
        expect(placement.left + placement.width).toBeLessThanOrEqual(800);
    });

    it("narrows the note to keep it off a longer text beside it", () => {
        const surroundings = around({ line: box({ top: 100, bottom: 130, right: 300 }), texts: [box({ top: 160, bottom: 190, right: 450 })], width: 400, height: 200, viewportHeight: 1000 });

        const placement = notePlacement(surroundings);

        expect(placement.width).toBeLessThan(400);
        expect(placement.left).toBeGreaterThan(450);
        expect(placement.top).toBe(100);
    });

    it("places the note below the line when a text beside it leaves too little room", () => {
        const surroundings = around({ line: box({ top: 100, bottom: 130, right: 700 }), texts: [box({ top: 100, bottom: 130, right: 700 })], width: 350, height: 200, viewportHeight: 1000 });

        const placement = notePlacement(surroundings);

        expect(placement.top).toBeGreaterThan(130);
    });

    it("places the note above the line when it fits only there", () => {
        const surroundings = around({ line: box({ top: 800, bottom: 830, right: 700 }), texts: [box({ top: 800, bottom: 830, right: 700 })], width: 350, height: 200, viewportHeight: 900 });

        const placement = notePlacement(surroundings);

        expect(placement.top + 200).toBeLessThan(800);
    });
});

function around({ line, texts, width, height, viewportHeight }: { line: Box; texts: readonly Box[]; width: number; height: number; viewportHeight: number }): NoteSurroundings {
    return { algorithm: box({ top: 0, bottom: 1000, right: 800 }), line, text: { ...line, left: 60 }, texts, width, heightAt: () => height, viewportHeight };
}

function box({ top, bottom, right }: { top: number; bottom: number; right: number }): Box {
    return { left: 0, top, right, bottom };
}
