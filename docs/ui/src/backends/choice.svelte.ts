import { Tabs } from "@/shared/tabs.svelte";

const BACKENDS = ["NumPy", "JAX"] as const;

export type Backend = (typeof BACKENDS)[number];

/**
 * The backend that the reader chose for every part of the docs that differs between the
 * backends.
 */
class BackendChoice {
    /**
     * The backends that the reader can choose, in the order in which the backends are offered.
     */
    readonly backends: readonly Backend[] = BACKENDS;

    /**
     * The backend that is chosen until the reader chooses another backend.
     */
    readonly initial: Backend = "NumPy";

    backend = $state<Backend>(this.initial);

    /**
     * Chooses the backend whose part of a `<faran-backends>` element is in `slot`, when one is.
     * Returns whether it chose one.
     */
    chooseSlot(slot: string): boolean {
        const backend = backendNamed(slot);
        if (backend === undefined) return false;
        this.backend = backend;
        return true;
    }

    /**
     * Chooses the backend called `name`, which must be one of the backends.
     */
    choose(name: string): void {
        const backend = backendNamed(name);
        if (backend === undefined) throw new Error(`Expected "${name}" to be one of the backends ${BACKENDS.join(", ")}, but it is not.`);
        this.backend = backend;
    }
}

export const backendChoice = new BackendChoice();

function backendNamed(name: string): Backend | undefined {
    return BACKENDS.find((backend) => backend === name);
}

/**
 * Creates tabs that show the chosen backend and choose the backend that the reader picks. Every
 * component with such tabs shows the same backend.
 */
export function backendTabs(id: string): Tabs {
    return new Tabs({ id, value: () => backendChoice.backend, choose: (name) => backendChoice.choose(name) });
}
