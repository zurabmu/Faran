<script lang="ts">
    import type { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
    import { AlgorithmTree } from "@/algorithm/algorithm-tree.svelte";
    import { LineNote } from "@/algorithm/line-note.svelte";
    import Note from "@/algorithm/Note.svelte";
    import { steps } from "@/algorithm/steps";
    import Steps from "@/algorithm/Steps.svelte";
    import type { ShownTree } from "@/algorithm/shown-tree";
    import type { Backend } from "@/backends/choice.svelte";

    let {
        host,
        backend,
        labelId,
        symbols,
        shown,
    }: { host: HTMLElement; backend: Backend; labelId: string; symbols: AlgorithmSymbols; shown: ShownTree } = $props();

    const id = $props.id();
    const algorithm = $derived(steps.read(host, backend));
    const tree = new AlgorithmTree({
        id,
        labelId: () => labelId,
        algorithm: () => algorithm,
        onFocus: (step) => note.followFocus(step),
        onSelect: (step) => note.followSelection(step),
    });
    const note = new LineNote({ id: `${id}-note`, tree });
</script>

<svelte:document onpointerdown={(event) => note.closeOutside(event)} onkeydown={(event) => note.closeOnEscape(event)} />

<ol class="lines" {...tree.api.getTreeProps()} style:--stage-levels={steps.stageLevelsIn(algorithm)} {@attach tree.root.attach} {@attach note.hoverCard.root.attach} {@attach shown.keep(tree)}>
    <Steps parent={algorithm} indexPath={[]} indent={0} stages={0} {tree} {note} {symbols} />
</ol>
<Note {note} />

<style>
    .lines {
        --number-width: 2.6em;
        --bar-width: 0.55em;

        margin: 0;
        padding: 0.45rem 0 0.55rem;
        outline: none;
        list-style: none;
    }

    @media (pointer: coarse) {
        .lines {
            --number-width: 2.4em;
        }
    }
</style>
