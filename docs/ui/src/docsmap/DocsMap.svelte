<svelte:options customElement={{ tag: "faran-docs-map" }} />

<script lang="ts">
    import Loading from "@/shared/Loading.svelte";
    import { destinationsOf } from "@/docsmap/destinations";
    import { MapView } from "@/docsmap/view.svelte";

    const view = new MapView(destinationsOf($host()));
    const { layout, session, homePress } = view;

    $effect(() => () => view.stop());
    $effect(() => session.followPage());
</script>

<div
    class="map"
    class:tall={view.tall}
    style:aspect-ratio="{layout.width} / {layout.height}"
    {@attach (element) => view.startWhenVisible(element)}
>
    {#if session.ready}
        <iframe class="scene" title="The planner driving to the page you point at" tabindex="-1" {@attach (frame) => session.showIn(frame)}></iframe>
    {/if}
    <button
        type="button"
        class="destination home upper"
        class:aimed={session.aimedAt === view.home}
        class:pressed={homePress.pressed}
        style:left={view.homePlacement.position.left}
        style:top={view.homePlacement.position.top}
        style:padding-left={view.homePlacement.indent}
        style:--room={view.homePlacement.room}
        aria-current="page"
        onpointerenter={(event) => view.aimAtPointer(event, view.home)}
        onfocus={(event) => view.aimAtFocus(event.currentTarget, view.home)}
        onclick={(event) => view.pressHome(event)}
        onanimationend={() => homePress.end()}
    >
        <span class="marker"></span>
        <span class="title">Home</span>
        <span class="description">You are here</span>
    </button>
    {#each view.markers as { destination, index, position, room, indent, upper, endAligned } (destination.href)}
        <a
            class="destination"
            class:aimed={session.aimedAt === index}
            class:upper
            class:end={endAligned}
            href={destination.href}
            style:left={position.left}
            style:top={position.top}
            style:--room={room}
            style:padding-left={indent}
            onpointerenter={(event) => view.aimAtPointer(event, index)}
            onfocus={(event) => view.aimAtFocus(event.currentTarget, index)}
            onclick={(event) => view.aimOrFollow(event, index)}
        >
            <span class="marker"></span>
            <span class="title">{destination.title}</span>
            <span class="description">{destination.description}</span>
        </a>
    {/each}
</div>
<p class="status" aria-live="polite">
    {#if session.status !== ""}
        <Loading label={session.status} active={!session.failed} />
    {:else if session.stepMilliseconds > 0}
        Faran planned the last step in {Math.round(session.stepMilliseconds)} ms, in your browser.
    {/if}
</p>

<style>
    :host {
        display: block;
        margin: 1.5rem 0 0.4rem;
    }

    .map {
        position: relative;
        width: 100%;
        font-family: var(--faran-font-text, system-ui, sans-serif);
    }

    .scene {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        border: 0;
        color-scheme: normal;
        pointer-events: none;
    }

    .destination {
        position: absolute;
        display: grid;
        grid-template-columns: auto;
        width: min(13rem, calc(var(--room, 100%) + 0.35rem));
        padding: 0;
        border: none;
        background: none;
        color: var(--faran-text-muted, #b8afc6);
        cursor: pointer;
        font: inherit;
        text-align: left;
        text-decoration: none;
        transform: translate(-0.35rem, -0.35rem);
    }

    .destination:not(.upper) {
        transform: translate(-0.35rem, calc(-100% + 0.35rem));
    }

    .destination.end {
        justify-items: end;
        text-align: right;
        transform: translate(calc(-100% + 0.35rem), -0.35rem);
    }

    .destination.end:not(.upper) {
        transform: translate(calc(-100% + 0.35rem), calc(-100% + 0.35rem));
    }

    .map:not(.tall) .home {
        width: 7rem;
    }

    .marker {
        width: 0.7rem;
        height: 0.7rem;
        border: 1px solid var(--faran-end-text, #a3a6ff);
        border-radius: 50%;
        background-color: var(--faran-bg, #0f0d17);
        transition:
            background-color 0.2s,
            border-color 0.2s;
    }

    .home .marker {
        border-color: var(--faran-start-text, #ffa487);
    }

    .destination:not(.upper) .marker {
        order: 3;
        margin-top: 0.3rem;
    }

    .title {
        margin-top: 0.3rem;
        color: var(--faran-text, #f1ecf4);
        font-size: 0.82rem;
        font-weight: 600;
    }

    .description {
        font-size: 0.68rem;
        line-height: 1.45;
    }

    .destination:is(:hover, :focus-visible, .aimed) .marker {
        border-color: var(--faran-start-text, #ffa487);
        background-color: var(--faran-start-text, #ffa487);
    }

    .destination:is(:hover, :focus-visible) .title {
        text-decoration: underline;
        text-decoration-color: var(--faran-end-text, #a3a6ff);
        text-decoration-thickness: 2px;
        text-underline-offset: 0.22em;
    }

    .destination:focus-visible {
        outline: none;
    }

    .home.pressed .marker {
        animation: press 0.45s cubic-bezier(0.22, 0.61, 0.36, 1);
    }

    @keyframes press {
        30% {
            transform: scale(0.6);
        }

        100% {
            transform: scale(1);
        }
    }

    .status {
        min-height: 1.2em;
        margin: 0;
        color: var(--faran-text-faint, #a59cb5);
        font-family: var(--faran-font-text, system-ui, sans-serif);
        font-size: 0.7rem;
    }

    @media (prefers-reduced-motion: reduce) {
        .home.pressed .marker {
            animation: none;
        }
    }

    .tall .destination {
        box-sizing: border-box;
        width: calc(var(--room) + 0.35rem);
    }

    .tall .marker {
        position: absolute;
        top: 0;
        left: 0;
    }

    .tall .title {
        margin-top: 0;
        line-height: 0.7rem;
    }
</style>
