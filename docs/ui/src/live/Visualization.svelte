<script lang="ts">
    import type { VisualizationData } from "@engine";
    import type { VisualizationPlayer } from "@/shared/player";
    import { mountPlayed } from "@/live/visualization";

    let { data, player }: { data: VisualizationData; player: VisualizationPlayer } = $props();
</script>

<div class="visualization" {@attach (element) => mountPlayed({ element, data, player })}></div>
