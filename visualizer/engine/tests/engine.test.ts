import { describe, expect, it } from "vitest";
import { animationFrom, boundsOf, cssColor, Playback } from "@engine";
import { dots, lines, square } from "@test/dsl/renderings";
import { StubFrames } from "@test/stubs/frames";

describe("view", () => {
    it("bounds cover lines and dots alike", () => {
        expect(boundsOf([lines([square({ side: 10 })]), dots([[-5, 20]])])).toEqual({ left: -5, right: 10, bottom: 0, top: 20 });
    });
});

describe("animation", () => {
    it("the first line holds the fixed parts and each further line a frame", () => {
        const fixedPart = { timeStepSize: 0.5, backgroundColor: [0, 0, 0, 255], background: [], charts: [], legend: [] };
        const frame = (step: number) => ({ step, renderings: [], info: [], samples: [] });

        const animation = animationFrom([fixedPart, frame(3), frame(4)].map((line) => JSON.stringify(line)).join("\n"));

        expect(animation.timeStepSize).toBe(0.5);
        expect(animation.frames.map((it) => it.step)).toEqual([3, 4]);
    });

    it("an animation needs a first line", () => {
        expect(() => animationFrom("\n")).toThrow("start with a line");
    });
});

describe("style", () => {
    it("colors keep their alpha", () => {
        expect(cssColor([255, 128, 0, 51])).toBe("rgba(255, 128, 0, 0.2)");
    });
});

describe("playback", () => {
    it("seeking stays within the steps of the animation", () => {
        const playback = new Playback({ stepCount: 10, timeStepSize: 0.1 });

        playback.seek(42);

        expect(playback.step).toBe(9);
    });

    it("an animation needs at least one step", () => {
        expect(() => new Playback({ stepCount: 0, timeStepSize: 0.1 })).toThrow("at least one step");
    });

    it("playback at twice the speed covers twice as many steps in the same time", () => {
        expect(stepsPlayedInOneSecond({ speed: 2 })).toBe(2 * stepsPlayedInOneSecond({ speed: 1 }));
    });

    it("resizing keeps the step within the new steps", () => {
        const playback = new Playback({ stepCount: 10, timeStepSize: 0.1 });

        playback.resize({ stepCount: 5, step: 8 });

        expect(playback.step).toBe(4);
    });

    it("resizing to more steps moves to the given step", () => {
        const playback = new Playback({ stepCount: 2, timeStepSize: 0.1 });

        playback.resize({ stepCount: 3, step: 2 });

        expect(playback.step).toBe(2);
    });

    it("playback stops calling a listener once it is removed", () => {
        const playback = new Playback({ stepCount: 10, timeStepSize: 0.1 });
        let called = false;
        const remove = playback.onChange(() => {
            called = true;
        });

        remove();
        playback.seek(3);

        expect(called).toBe(false);
    });
});

function stepsPlayedInOneSecond({ speed }: { speed: number }): number {
    const frames = new StubFrames();
    const playback = new Playback({ stepCount: 100, timeStepSize: 0.1, clock: frames });
    playback.speed = speed;

    playback.play();
    frames.showFrameAt(1000);

    return playback.step;
}
