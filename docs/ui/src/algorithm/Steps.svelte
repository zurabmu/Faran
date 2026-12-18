<script lang="ts">
    import type { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
    import type { AlgorithmTree } from "@/algorithm/algorithm-tree.svelte";
    import type { LineNote } from "@/algorithm/line-note.svelte";
    import Row from "@/algorithm/Row.svelte";
    import { type Step, steps } from "@/algorithm/steps";
    import Steps from "@/algorithm/Steps.svelte";

    let {
        parent,
        indexPath,
        indent,
        stages,
        tree,
        note,
        symbols,
    }: { parent: Step; indexPath: readonly number[]; indent: number; stages: number; tree: AlgorithmTree; note: LineNote; symbols: AlgorithmSymbols } = $props();
</script>

{#each parent.steps as step, index (step.value)}
    {@const path = [...indexPath, index]}
    <li class={step.rowClass} {...tree.stepProps(step, path)} style:--stage={stages}>
        <Row {step} indexPath={path} {indent} {tree} {note} {symbols} />
        {#if steps.hasBody(step)}
            <ol class="body" {...tree.bodyProps(step, path)}>
                <Steps parent={step} indexPath={path} indent={step.indentInside(indent)} stages={step.stagesInside(stages)} {tree} {note} {symbols} />
            </ol>
        {/if}
    </li>
{/each}

<style>
    .body {
        margin: 0;
        padding: 0;
        list-style: none;
    }

    .stage {
        position: relative;
    }

    .stage::before {
        position: absolute;
        top: 0.8em;
        bottom: 0.45em;
        left: calc(var(--number-width) + 0.15em + var(--stage) * var(--bar-width));
        width: 2px;
        border-radius: 1px;
        background-color: rgba(127, 131, 240, 0.5);
        content: "";
    }
</style>
