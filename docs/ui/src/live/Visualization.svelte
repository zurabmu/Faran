<script lang="ts">
    import { type ExportedVisualization, type VisualizationPlayer, visualizationFrame } from "@/shared/player";

    let { title, visualization, player }: { title: string; visualization: ExportedVisualization; player: VisualizationPlayer } = $props();
</script>

<iframe {title} {@attach (element) => player.show(visualization, { frame: visualizationFrame(element) })}></iframe>

<style>
    iframe {
        display: block;
        width: 100%;
        height: 100%;
        border: 0;
    }
</style>
