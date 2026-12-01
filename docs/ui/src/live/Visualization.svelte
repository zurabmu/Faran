<script lang="ts">
    import type { VisualizationPlayer } from "@/shared/player";

    let { title, page, player }: { title: string; page: string; player: VisualizationPlayer } = $props();
</script>

<iframe {title} srcdoc={page} {@attach (frame) => player.connect(frame)}></iframe>

<style>
    iframe {
        display: block;
        width: 100%;
        height: 100%;
        border: 0;
    }
</style>
