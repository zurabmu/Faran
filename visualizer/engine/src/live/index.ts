import { decode } from "@engine/decode";
import { forwarded, type LiveParts, served } from "@engine/live/parts";
import { type MountedPlayer, player } from "@engine/player";

export type { LiveParts } from "@engine/live/parts";

const LIVE_FRAME_LIMIT = 10_000;

/**
 * Shows a visualization while the frames of the visualization are still arriving.
 */
export const live = {
    /**
     * Mounts a player in `container` once the visualization data and the first frame have arrived
     * from `parts`, and adds each later frame. The player keeps only the latest frames, up to a
     * fixed limit. The returned promise is fulfilled as soon as the player is mounted, and the value
     * of the promise is the mounted player.
     */
    mount(container: HTMLElement, parts: LiveParts, { controls, smoothing, legend }: { controls: boolean; smoothing: boolean; legend: boolean }): Promise<MountedPlayer> {
        return new Promise((resolve) => {
            let data: string | undefined;
            let mounted: MountedPlayer | undefined;
            parts.onPart((part) => {
                if (data === undefined) data = part;
                else if (mounted === undefined) {
                    mounted = player.mount(container, decode.dataWithFrame({ data, frame: part }), {
                        autoplay: false,
                        controls,
                        smoothing,
                        legend,
                        frameLimit: LIVE_FRAME_LIMIT,
                    });
                    resolve(mounted);
                } else mounted.add(decode.frame(part));
            });
        });
    },

    served,
    forwarded,
};
