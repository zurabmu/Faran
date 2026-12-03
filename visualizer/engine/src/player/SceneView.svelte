<script lang="ts">
    import type { Rendering } from "@engine/data";
    import { SceneCanvas } from "@engine/scene";
    import type { Framing } from "@engine/view";

    let { renderings, framing }: { renderings: readonly Rendering[]; framing: Framing } = $props();

    function attachScene(canvas: HTMLCanvasElement): () => void {
        const scene = SceneCanvas.on(canvas);
        $effect(() => scene.draw({ renderings, ...framing }));
        return () => scene.dispose();
    }
</script>

<canvas {@attach attachScene}></canvas>

<style>
    canvas {
        position: absolute;
        inset: 0;
        display: block;
        width: 100%;
        height: 100%;
    }
</style>
