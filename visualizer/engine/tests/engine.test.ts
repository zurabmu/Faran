import { describe, expect, it } from "vitest";
import { decode, Playback, style, view } from "@engine";
import { encoded } from "@test/dsl/encoded";
import { dots, lines, square } from "@test/dsl/renderings";
import { StubFrames } from "@test/stubs/frames";

describe("view", () => {
    it("bounds cover lines and dots alike", () => {
        expect(view.boundsOf([lines([square({ side: 10 })]), dots([[-5, 20]])])).toEqual({ left: -5, right: 10, bottom: 0, top: 20 });
    });
});

describe("decoding", () => {
    it("a saved visualization keeps the steps of its frames", () => {
        expect(decode.data(encoded.visualization({ steps: [3, 4] })).frames.map((it) => it.step)).toEqual([3, 4]);
    });

    it("visualization data holds the frame it is decoded with", () => {
        const data = decode.dataWithFrame({ data: encoded.data(), frame: encoded.frame({ step: 7 }) });

        expect(data.frames.map((it) => it.step)).toEqual([7]);
    });

    it("a frame keeps its step", () => {
        expect(decode.frame(encoded.frame({ step: 7 })).step).toBe(7);
    });

    it("visualization data cannot be decoded from empty text", () => {
        expect(() => decode.data("")).toThrow("the text is empty");
    });
});

describe("style", () => {
    it("colors keep their alpha", () => {
        expect(style.cssColor([255, 128, 0, 51])).toBe("rgba(255, 128, 0, 0.2)");
    });
});

describe("playback", () => {
    it("seeking stays within the steps of the visualization", () => {
        const playback = new Playback({ stepCount: 10, timeStepSize: 0.1 });

        playback.seek(42);

        expect(playback.step).toBe(9);
    });

    it("a visualization must have at least one step", () => {
        expect(() => new Playback({ stepCount: 0, timeStepSize: 0.1 })).toThrow("at least one step");
    });

    it("playback at twice the speed covers twice as many steps in the same time", () => {
        expect(stepsPlayedInOneSecond({ speed: 2 })).toBe(2 * stepsPlayedInOneSecond({ speed: 1 }));
    });

    it("resizing keeps the step within the new steps", () => {
        const playback = new Playback({ stepCount: 10, timeStepSize: 0.1 });
        playback.seek(8);

        playback.resize({ stepCount: 5, step: playback.step });

        expect(playback.step).toBe(4);
    });

    it("resizing to more steps moves to the given step", () => {
        const playback = new Playback({ stepCount: 2, timeStepSize: 0.1 });
        playback.seek(1);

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
