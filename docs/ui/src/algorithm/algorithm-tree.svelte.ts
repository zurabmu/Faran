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
type StepCollection = ReturnType<typeof treeView.collection<Step>>;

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
 * the tree while the `<script>` block of a Svelte component runs, not later in an event handler or
 * a callback.
 */
export class AlgorithmTree implements StepControls {
    readonly root = new RootNode();
    readonly api: treeView.Api<PropTypes, Step>;
    readonly #id: string;
    readonly #algorithm: Step;
    readonly #onFocus: (step: Step) => void;
    readonly #onSelect: (step: Step) => void;
    readonly #rows = new Map<string, HTMLElement>();

    constructor({ id, algorithm, onFocus, onSelect }: AlgorithmTreeOptions) {
        this.#id = id;
        this.#algorithm = algorithm;
        this.#onFocus = onFocus;
        this.#onSelect = onSelect;
        const collection = collectionOf(algorithm);
        const service = useMachine(treeView.machine, () => this.#machineProps(collection));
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
    readonly rowIdOf = (value: string): string => `${this.#id}:row:${value}`;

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
        const line = steps.nestedIn(this.#algorithm).find((step) => step.id === id);
        if (line === undefined) return;
        await this.#unfoldParentsOf(line);
        this.#focusAndSelect(line);
        this.#scrollTo(line);
    }

    #machineProps(collection: StepCollection): Partial<treeView.Props<Step>> {
        return {
            id: this.#id,
            ids: { node: this.rowIdOf, tree: treeIdOf(this.#id) },
            getRootNode: this.root.get,
            collection,
            defaultExpandedValue: collection.getBranchValues(),
            expandOnClick: false,
            typeahead: false,
            onFocusChange: ({ focusedValue }) => this.#followFocus(focusedValue),
            onSelectionChange: ({ selectedValue }) => this.#followSelection(selectedValue),
        };
    }

    #followFocus(focused: string | null): void {
        if (focused === null) return;
        this.#keepOnlyFocused(focused);
        this.#onFocus(this.stepOf(focused));
    }

    #followSelection(selected: readonly string[]): void {
        for (const step of selected.map((value) => this.stepOf(value))) {
            this.#onSelect(step);
            step.select(this);
        }
    }

    async #unfoldParentsOf(line: Step): Promise<void> {
        const parents = this.api.collection.getParentNodes(line.value);
        this.api.expand(parents.map((parent) => parent.value));
        await tick();
    }

    #focusAndSelect(line: Step): void {
        this.api.focus(line.value);
        this.api.select([line.value]);
    }

    #scrollTo(line: Step): void {
        const row = this.#rows.get(line.value);
        if (row === undefined) throw new Error(`Expected the row of line ${line.number} to be shown, but the row is not shown.`);
        row.scrollIntoView({ block: "center" });
        if (!prefersReducedMotion.current) row.animate(ARRIVAL_FLASH.keyframes, ARRIVAL_FLASH.duration);
    }

    #keepOnlyFocused(focused: string): void {
        if (!this.api.selectedValue.includes(focused)) this.api.deselect();
    }
}

function collectionOf(algorithm: Step): StepCollection {
    return treeView.collection<Step>({
        rootNode: algorithm,
        nodeToValue: (step) => step.value,
        nodeToString: (step) => step.number,
        nodeToChildren: (step) => [...step.steps],
    });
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
