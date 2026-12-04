import { describe, expect, it } from "vitest";
import { control, decode, type Frame, type FrameTransition, Playback, type Point, type Rendering, style, transition, view } from "@engine";
import { encoded } from "@test/dsl/encoded";
import { commands, events } from "@test/dsl/protocol";
import { dots, lines, square } from "@test/dsl/renderings";
import { StubChannel } from "@test/stubs/channel";
import { StubFrames } from "@test/stubs/frames";

describe("view", () => {
    it("bounds cover lines and dots alike", () => {
        expect(view.boundsOf([lines([square({ side: 10 })]), dots([[-5, 20]])])).toEqual({ left: -5, right: 10, bottom: 0, top: 20 });
    });

    it("a fixed region is shown, when the selected fixed region does not contain all renderings", () => {
        const framing = view.framingOf({ region: { kind: "fixed", left: 0, bottom: 0, right: 4, top: 3 }, renderings: [dots([[10, 10]])] });

        expect(framing).toEqual({ bounds: expect.objectContaining({ left: 0, bottom: 0, right: 4, top: 3 }), padding: 0 });
    });

    it("a fitted region contains everything", () => {
        const framing = view.framingOf({ region: { kind: "fitted" }, renderings: [dots([[10, 10]]), dots([[12, 14]])] });

        expect(framing.bounds).toEqual({ left: 10, bottom: 10, right: 12, top: 14 });
    });

    it("a fitted region has padding", () => {
        const framing = view.framingOf({ region: { kind: "fitted" }, renderings: [dots([[10, 10]]), dots([[12, 14]])] });

        expect(framing.padding).toBeGreaterThan(0);
    });
});

describe("transitions", () => {
    it("an instant transition shows each frame at once", () => {
        const shown: Frame[] = [];
        const instant = transition.instant((frame) => shown.push(frame));

        instant.moveTo(frameWith([dots([[0, 0]])]));
        instant.moveTo(frameWith([dots([[10, 0]])]));

        expect(shown.map(dotPosition)).toEqual([
            [0, 0],
            [10, 0],
        ]);
    });

    it("a smooth transition shows the first frame at once", () => {
        const { shown, smooth } = smoothTransition({ firstMoveMilliseconds: 100 });

        smooth.moveTo(frameWith([dots([[0, 0]])]));

        expect(dotPosition(shown.at(-1))).toEqual([0, 0]);
    });

    it("a smooth transition shows the renderings halfway between two frames halfway through a move", () => {
        const { shown, smooth, frames } = smoothTransition({ firstMoveMilliseconds: 100 });
        const lastFrameAt = sendFramesOfAMovingDot({ smooth, frames, count: 2, millisecondsApart: 100, spacing: 10 });

        frames.showFrameAt(lastFrameAt + 50);

        expect(dotPosition(shown.at(-1))).toEqual([5, 0]);
    });

    it("a smooth transition stops at the next frame when the move ends", () => {
        const { shown, smooth, frames } = smoothTransition({ firstMoveMilliseconds: 100 });
        const lastFrameAt = sendFramesOfAMovingDot({ smooth, frames, count: 2, millisecondsApart: 100, spacing: 10 });

        frames.showFrameAt(lastFrameAt + 100);
        const shownAtEnd = shown.length;
        frames.showFrameAt(lastFrameAt + 200);

        expect(dotPosition(shown.at(-1))).toEqual([10, 0]);
        expect(shown).toHaveLength(shownAtEnd);
    });

    it("a smooth transition ends each move as the next frame comes when frames come at a steady rate", () => {
        const { shown, smooth, frames } = smoothTransition({ firstMoveMilliseconds: 100 });
        const lastFrameAt = sendFramesOfAMovingDot({ smooth, frames, count: 31, millisecondsApart: 200, spacing: 10 });

        frames.showFrameAt(lastFrameAt + 190);
        const shortlyBefore = dotPosition(shown.at(-1));
        frames.showFrameAt(lastFrameAt + 200);

        expect(shortlyBefore[0]).toBeLessThan(300);
        expect(dotPosition(shown.at(-1))).toEqual([300, 0]);
    });

    it("a pause in the frames does not slow down the moves of a smooth transition after the pause", () => {
        const { shown, smooth, frames } = smoothTransition({ firstMoveMilliseconds: 100 });
        const lastFrameAt = sendFramesOfAMovingDot({ smooth, frames, count: 3, millisecondsApart: 100, spacing: 10 });
        frames.showFrameAt(lastFrameAt + 1000);
        smooth.moveTo(frameWith([dots([[30, 0]])]));

        frames.showFrameAt(lastFrameAt + 1050);

        expect(dotPosition(shown.at(-1))).toEqual([25, 0]);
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

describe("control", () => {
    it("a controlled player reports that it is ready before it sends its state", () => {
        const playback = new Playback({ stepCount: 10, timeStepSize: 0.5 });
        playback.speed = 2;
        const channel = new StubChannel();

        control.connect(playback, channel);

        expect(channel.sent).toEqual([events.ready(), events.state({ step: 0, last: 9, playing: false, seconds: 0, endSeconds: 4.5, speed: 2 })]);
    });

    it("a play command starts the playback", () => {
        const { playback, channel } = controlled({ stepCount: 10, timeStepSize: 0.1 });

        channel.deliver(commands.play());

        expect(playback.playing).toBe(true);
    });

    it("a pause command stops the playback", () => {
        const { playback, channel } = controlled({ stepCount: 10, timeStepSize: 0.1 });
        playback.play();

        channel.deliver(commands.pause());

        expect(playback.playing).toBe(false);
    });

    it("a seek command moves the playback to the given step", () => {
        const { playback, channel } = controlled({ stepCount: 10, timeStepSize: 0.1 });

        channel.deliver(commands.seek({ step: 4 }));

        expect(playback.step).toBe(4);
    });

    it("a speed command changes the playback speed", () => {
        const { playback, channel } = controlled({ stepCount: 10, timeStepSize: 0.1 });

        channel.deliver(commands.speed({ factor: 2 }));

        expect(playback.speed).toBe(2);
    });

    it("the player sends its state after every change of the playback", () => {
        const { playback, channel } = controlled({ stepCount: 10, timeStepSize: 0.5 });

        playback.speed = 2;
        playback.seek(4);

        expect(channel.lastSent).toEqual(events.state({ step: 4, last: 9, playing: false, seconds: 2, endSeconds: 4.5, speed: 2 }));
    });

    it("a message that is not a command is rejected", () => {
        const { channel } = controlled({ stepCount: 10, timeStepSize: 0.1 });

        expect(() => channel.deliver({ type: "rewind" })).toThrow("Expected a player command");
    });

    it("a seek command without a step is rejected", () => {
        const { channel } = controlled({ stepCount: 10, timeStepSize: 0.1 });

        expect(() => channel.deliver({ type: "seek" })).toThrow('to have a number in "step"');
    });
});

function smoothTransition({ firstMoveMilliseconds }: { firstMoveMilliseconds: number }): { shown: Frame[]; smooth: FrameTransition; frames: StubFrames } {
    const shown: Frame[] = [];
    const frames = new StubFrames();
    return { shown, smooth: transition.smooth((frame) => shown.push(frame), { clock: frames, firstMoveMilliseconds }), frames };
}

function sendFramesOfAMovingDot({
    smooth,
    frames,
    count,
    millisecondsApart,
    spacing,
}: { smooth: FrameTransition; frames: StubFrames; count: number; millisecondsApart: number; spacing: number }): number {
    for (let index = 0; index < count; index++) {
        frames.showFrameAt(index * millisecondsApart);
        smooth.moveTo(frameWith([dots([[index * spacing, 0]])]));
    }
    return (count - 1) * millisecondsApart;
}

function frameWith(renderings: readonly Rendering[]): Frame {
    return { step: 0, renderings, info: [], samples: [] };
}

function dotPosition(frame: Frame | undefined): Point {
    const rendering = frame?.renderings[0];
    if (rendering?.kind !== "dots" || rendering.positions[0] === undefined) throw new Error(`Expected a frame with a dot, but got ${JSON.stringify(frame)}.`);
    return rendering.positions[0];
}

function controlled({ stepCount, timeStepSize }: { stepCount: number; timeStepSize: number }): { playback: Playback; channel: StubChannel } {
    const playback = new Playback({ stepCount, timeStepSize, clock: new StubFrames() });
    const channel = new StubChannel();
    control.connect(playback, channel);
    return { playback, channel };
}

function stepsPlayedInOneSecond({ speed }: { speed: number }): number {
    const frames = new StubFrames();
    const playback = new Playback({ stepCount: 100, timeStepSize: 0.1, clock: frames });
    playback.speed = speed;

    playback.play();
    frames.showFrameAt(1000);

    return playback.step;
}
