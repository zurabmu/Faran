import { describe, expect, it } from "vitest";
import { ExportedVisualization, VisualizationPlayer } from "@/shared/player";
import { events } from "@test/dsl/events";
import { StubFrame } from "@test/stubs/frame";

describe("visualization player", () => {
    it("loads the visualization into the frame", () => {
        const player = new VisualizationPlayer();
        const frame = new StubFrame();
        const shownVisualization = visualization();

        player.show(shownVisualization, { frame });

        expect(frame.loaded).toEqual([shownVisualization]);
    });

    it("shows the playback state that the visualization sends", () => {
        const { player, frame } = shown();

        frame.deliver(events.state({ step: 3, last: 9, playing: true, seconds: 0.3, endSeconds: 0.9 }));

        expect(stateOf(player)).toEqual({ ready: true, step: 3, last: 9, playing: true, seconds: 0.3, endSeconds: 0.9 });
    });

    it("sends the speed picked so far once the visualization is ready", () => {
        const { player, frame } = shown();
        player.changeSpeed(2);

        frame.deliver(events.ready());

        expect(frame.sent.at(-1)).toEqual({ type: "speed", factor: 2 });
    });

    it("is not ready after it disconnects", () => {
        const player = new VisualizationPlayer();
        const frame = new StubFrame();
        const disconnect = player.show(visualization(), { frame });
        frame.deliver(events.state());

        disconnect();

        expect(player.ready).toBe(false);
    });

    it("fails on a message that is not a player event", () => {
        const { frame } = shown();

        expect(() => frame.deliver({ type: "unknown" })).toThrow(/Expected a player event/);
    });

    it("fails on a state whose step is not a number", () => {
        const { frame } = shown();

        expect(() => frame.deliver({ ...events.state(), step: "3" })).toThrow(/a number in "step", but "step" holds "3"/);
    });
});

function stateOf({ ready, step, last, playing, seconds, endSeconds }: VisualizationPlayer) {
    return { ready, step, last, playing, seconds, endSeconds };
}

function shown(): { player: VisualizationPlayer; frame: StubFrame } {
    const player = new VisualizationPlayer();
    const frame = new StubFrame();
    player.show(visualization(), { frame });
    return { player, frame };
}

function visualization(): ExportedVisualization {
    return new ExportedVisualization("<!doctype html><title>Visualization</title>");
}
