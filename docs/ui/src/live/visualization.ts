import type { VisualizationData } from "@engine";
import type { VisualizationPlayer } from "@/shared/player";

/**
 * Mounts a player of `data` in `element` and lets `player` control it. Returns a function that disconnects the player and removes the player from `element`.
 */
export function mountPlayed({ element, data, player }: { element: HTMLElement; data: VisualizationData; player: VisualizationPlayer }): () => void {
    const mounted = import("@engine").then(({ mountPlayer }) => {
        const mount = mountPlayer(element, data, { autoplay: true, controls: false });
        return { mount, disconnect: player.connect(mount.playback) };
    });
    return () =>
        void mounted.then(({ mount, disconnect }) => {
            disconnect();
            mount.destroy();
        });
}
