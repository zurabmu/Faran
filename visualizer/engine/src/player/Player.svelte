<script lang="ts">
    import type { Frame, VisualizationData } from "@engine/data";
    import type { Playback } from "@engine/playback.svelte";
    import { style } from "@engine/style";
    import Controls from "@engine/player/Controls.svelte";
    import Legend from "@engine/player/Legend.svelte";
    import SceneView from "@engine/player/SceneView.svelte";
    import SidePanel from "@engine/player/SidePanel.svelte";
    import { PlayerView } from "@engine/player/view.svelte";
    import type { FrameTransition } from "@engine/transition";

    let {
        data,
        playback,
        transition,
        showsControls,
        showsLegend,
        legendOpen,
    }: {
        data: VisualizationData;
        playback: Playback;
        transition: (show: (frame: Frame) => void) => FrameTransition;
        showsControls: boolean;
        showsLegend: boolean;
        legendOpen: boolean;
    } = $props();

    const view = new PlayerView(() => ({ data, playback, transition }));
</script>

<div class="player">
    <div class="layout" class:single-column={!view.hasSidePanel} style:background-color={style.cssColor(data.backgroundColor)}>
        <div class="stage">
            <SceneView renderings={[...data.background, ...view.sceneFrame.renderings]} framing={view.framing} />
            {#if showsLegend}
                <Legend entries={data.legend} open={legendOpen} />
            {/if}
        </div>
        {#if view.hasSidePanel}
            <SidePanel rows={view.frame.info} charts={data.charts} frames={data.frames} index={playback.step} seek={(index) => playback.seek(index)} />
        {/if}
        {#if showsControls}
            <Controls {playback} shownStep={view.frame.step} lastStep={view.lastFrame.step} />
        {/if}
    </div>
</div>

<style>
    .player {
        container: faran-player / inline-size;
        width: 100%;
        height: 100%;
    }

    .player :global(*) {
        box-sizing: border-box;
    }

    .layout {
        --text: var(--faran-text, #f1ecf4);
        --muted: var(--faran-text-muted, #b8afc6);
        --faint: var(--faran-text-faint, #a59cb5);
        --rule: var(--faran-rule, #2b2636);
        --rule-strong: var(--faran-rule-strong, #3e3650);
        --surface: var(--faran-surface, #17141f);
        --accent: var(--faran-start-text, #ffa487);
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(13rem, 17rem);
        grid-template-rows: minmax(0, 1fr) auto;
        width: 100%;
        height: 100%;
        min-height: 18rem;
        color: var(--text);
        font: 13px/1.45 var(--faran-font-text, "Source Sans 3", system-ui, sans-serif);
    }

    .layout.single-column {
        grid-template-columns: minmax(0, 1fr);
    }

    .stage {
        position: relative;
        min-width: 0;
        min-height: 0;
    }

    @container faran-player (max-width: 40rem) {
        .layout {
            grid-template-columns: minmax(0, 1fr);
            grid-template-rows: minmax(14rem, 1fr) auto minmax(0, 8.5rem);
        }
    }
</style>
