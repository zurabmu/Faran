import { normalizeProps, type PropTypes, useMachine } from "@zag-js/svelte";
import * as treeView from "@zag-js/tree-view";
import { tick } from "svelte";
import type { Attachment } from "svelte/attachments";
import { prefersReducedMotion } from "svelte/motion";
import { type Step, type StepControls, steps } from "@/algorithm/steps";
import { listen } from "@/shared/dom/events";
import { followLinkedIds } from "@/shared/dom/linked";
import { RootNode } from "@/shared/dom/root";

type TreeProps = ReturnType<treeView.Api["getItemProps"]>;

const ARRIVAL_FLASH = { keyframes: [{ backgroundColor: "rgba(240, 138, 106, 0.28)" }, { backgroundColor: "transparent" }], duration: 1200 };

interface AlgorithmTreeOptions {
    /**
     * The ID that the IDs of the rows start with.
     */
    readonly id: string;

    /**
     * The step that contains the steps at the top of the algorithm, as `steps.read` returns the step.
     */
    readonly algorithm: Step;

    /**
     * Called with the step whose row gets the focus.
     */
    readonly onFocus: (step: Step) => void;

    /**
     * Called with the step whose row is selected.
     */
    readonly onSelect: (step: Step) => void;
}

/**
 * The rows of an `/// algorithm` block as an accessible tree. The reader moves the focus between
 * the rows, folds the body of a row, and selects a line to keep the note of the line open. Create
 * the tree while a component initializes.
 */
export class AlgorithmTree implements StepControls {
    readonly root = new RootNode();
    readonly api: treeView.Api<PropTypes, Step>;
    readonly #id: string;
    readonly #algorithm: Step;
    readonly #rows = new Map<string, HTMLElement>();

    constructor({ id, algorithm, onFocus, onSelect }: AlgorithmTreeOptions) {
        this.#id = id;
        this.#algorithm = algorithm;
        const collection = treeView.collection<Step>({
            rootNode: algorithm,
            nodeToValue: (step) => step.value,
            nodeToString: (step) => step.number,
            nodeToChildren: (step) => [...step.steps],
        });
        const service = useMachine(treeView.machine, () => ({
            id,
            ids: { node: (value: string) => this.rowIdOf(value), tree: treeIdOf(id) },
            getRootNode: this.root.get,
            collection,
            defaultExpandedValue: collection.getBranchValues(),
            expandOnClick: false,
            typeahead: false,
            onFocusChange: ({ focusedValue }: treeView.FocusChangeDetails) => {
                if (focusedValue === null) return;
                this.#keepOnlyFocused(focusedValue);
                onFocus(this.stepOf(focusedValue));
            },
            onSelectionChange: ({ selectedValue }: treeView.SelectionChangeDetails) => {
                for (const step of selectedValue.map((value) => this.stepOf(value))) {
                    onSelect(step);
                    step.select(this);
                }
            },
        }));
        this.api = $derived(treeView.connect(service, normalizeProps));
    }

    /**
     * The selected steps. The note of a selected line stays open.
     */
    get selected(): Step[] {
        return this.api.selectedValue.map((value) => this.stepOf(value));
    }

    /**
     * Returns the ID of the row of the step with the value `value`.
     */
    rowIdOf(value: string): string {
        return `${this.#id}:row:${value}`;
    }

    /**
     * Returns the step with the value `value`. Throws when the algorithm has no such step.
     */
    stepOf(value: string): Step {
        const step = this.api.collection.findNode(value);
        if (step === undefined) throw new Error(`Expected a step with the value ${value}, but the algorithm has none.`);
        return step;
    }

    /**
     * Returns the props of the list item of `step`, which is a branch when the step has a body,
     * and contains only the row otherwise.
     */
    stepProps(step: Step, indexPath: readonly number[]): TreeProps {
        return steps.hasBody(step) ? this.api.getBranchProps(nodeOf(step, indexPath)) : { role: "none" };
    }

    /**
     * Returns the props of the row of `step`, which is a branch control when the step has a body,
     * and an item otherwise.
     */
    rowProps(step: Step, indexPath: readonly number[]): TreeProps {
        const node = nodeOf(step, indexPath);
        return steps.hasBody(step) ? this.api.getBranchControlProps(node) : this.api.getItemProps(node);
    }

    /**
     * Returns the props of the list that contains the body of `step`.
     */
    bodyProps(step: Step, indexPath: readonly number[]): TreeProps {
        return this.api.getBranchContentProps(nodeOf(step, indexPath));
    }

    /**
     * Returns the props of an element that folds or unfolds the body of `step` when clicked.
     */
    foldProps(step: Step, indexPath: readonly number[]): TreeProps {
        return this.api.getBranchTriggerProps(nodeOf(step, indexPath));
    }

    /**
     * Keeps a click on a link in the text of a row from selecting the row.
     */
    readonly passLinkClicks: Attachment<HTMLElement> = (text) =>
        listen(
            text,
            "click",
            (event) => {
                if (isOnLink(event)) event.stopPropagation();
            },
            {},
        );

    /**
     * Whether `event` happened inside the rows.
     */
    happenedInside(event: Event): boolean {
        return event.composedPath().some((target) => target instanceof Element && target.id === treeIdOf(this.#id));
    }

    isFolded(step: Step): boolean {
        return steps.hasBody(step) && !this.api.expandedValue.includes(step.value);
    }

    toggleFold(step: Step): void {
        if (this.isFolded(step)) this.api.expand([step.value]);
        else this.api.collapse([step.value]);
    }

    deselect(): void {
        this.api.deselect();
    }

    /**
     * Returns an attachment that keeps the row element of `step`.
     */
    keepRow(step: Step): Attachment<HTMLElement> {
        return (element) => {
            this.#rows.set(step.value, element);
            return () => this.#rows.delete(step.value);
        };
    }

    /**
     * Reveals the line that the address links to, now and whenever the address changes or a link
     * to the line in the address is clicked again.
     */
    readonly followLinks: Attachment<HTMLElement> = () => followLinkedIds((id) => void this.reveal(id));

    /**
     * Unfolds the rows around the line with the ID `id`, then selects, focuses and scrolls to the
     * line. Does nothing when no line has the ID.
     */
    async reveal(id: string): Promise<void> {
        const step = steps.nestedIn(this.#algorithm).find((candidate) => candidate.id === id);
        if (step === undefined) return;
        this.api.expand(this.api.collection.getParentNodes(step.value).map((parent) => parent.value));
        await tick();
        this.api.focus(step.value);
        this.api.select([step.value]);
        this.#scrollTo(step);
    }

    #scrollTo(step: Step): void {
        const row = this.#rows.get(step.value);
        if (row === undefined) throw new Error(`Expected the row of line ${step.number} to be shown, but the row is not shown.`);
        row.scrollIntoView({ block: "center" });
        if (!prefersReducedMotion.current) row.animate(ARRIVAL_FLASH.keyframes, ARRIVAL_FLASH.duration);
    }

    #keepOnlyFocused(focused: string): void {
        if (!this.api.selectedValue.includes(focused)) this.api.deselect();
    }
}

function isOnLink(event: MouseEvent): boolean {
    return event.target instanceof Element && event.target.closest("a") !== null;
}

function nodeOf(step: Step, indexPath: readonly number[]): treeView.NodeProps {
    return { node: step, indexPath: [...indexPath] };
}

function treeIdOf(id: string): string {
    return `${id}:tree`;
}
