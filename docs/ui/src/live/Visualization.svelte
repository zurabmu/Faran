<script lang="ts">
    import type { ExportedVisualization, VisualizationPlayer } from "@/shared/player";

    let { title, visualization, player }: { title: string; visualization: ExportedVisualization; player: VisualizationPlayer } = $props();
</script>

<iframe {title} {@attach (frame) => player.show(visualization, { frame })}></iframe>

<style>
    iframe {
        display: block;
        width: 100%;
        height: 100%;
        border: 0;
    }
</style>
