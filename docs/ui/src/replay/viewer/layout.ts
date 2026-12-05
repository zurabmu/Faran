import type { BlueprintJson } from "@rerun-io/web-viewer";

const CONTAINER = "ContainerBlueprint";
const VIEWPORT = "/viewport";

type Entry = Record<string, unknown>;

/**
 * Returns the blueprint with its columns stacked from top to bottom, for a viewer too narrow to
 * show them side by side. The views of each column after the first are shown in tabs. Throws
 * when the blueprint does not lay out its views in columns.
 */
export function stackedLayout(blueprint: BlueprintJson): BlueprintJson {
    const rootPath = rootContainerPathOf(blueprint);
    const { col_shares, ...root } = columnsAt(blueprint, rootPath);
    const stacked: BlueprintJson = { ...blueprint, [rootPath]: containerEntry({ ...root, container_kind: "Vertical", row_shares: col_shares }) };
    const columnsAfterFirst = contentsOf(blueprint, rootPath).slice(1);
    for (const column of columnsAfterFirst.filter((path) => isContainer(blueprint, path))) {
        for (const nested of tabsIn(blueprint, column)) delete stacked[nested];
        stacked[column] = containerEntry(tabsOf(blueprint, column));
    }
    return stacked;
}

function rootContainerPathOf(blueprint: BlueprintJson): string {
    const root = blueprint[VIEWPORT]?.["ViewportBlueprint"]?.["root_container"];
    if (typeof root !== "string") throw new Error(`Expected the blueprint to name a root container in ${VIEWPORT}, but it names ${String(root)}.`);
    return `/container/${root}`;
}

function columnsAt(blueprint: BlueprintJson, path: string): Entry {
    const container = containerAt(blueprint, path);
    const isColumns = container["container_kind"] === "Horizontal" && Array.isArray(container["col_shares"]);
    if (!isColumns) throw new Error(`Expected the root container ${path} to be columns with shares, but it is ${JSON.stringify(container)}.`);
    return container;
}

function tabsOf(blueprint: BlueprintJson, column: string): Entry {
    const contents = contentsOf(blueprint, column).flatMap((content) => (isTabs(blueprint, content) ? contentsOf(blueprint, content) : [content]));
    return { container_kind: "Tabs", contents, visible: true, active_tab: contents[0] };
}

function tabsIn(blueprint: BlueprintJson, column: string): string[] {
    return contentsOf(blueprint, column).filter((content) => isTabs(blueprint, content));
}

function isTabs(blueprint: BlueprintJson, path: string): boolean {
    return isContainer(blueprint, path) && containerAt(blueprint, path)["container_kind"] === "Tabs";
}

function isContainer(blueprint: BlueprintJson, path: string): boolean {
    return blueprint[path]?.[CONTAINER] !== undefined;
}

function contentsOf(blueprint: BlueprintJson, path: string): string[] {
    const contents = containerAt(blueprint, path)["contents"];
    const isPaths = Array.isArray(contents) && contents.every((content) => typeof content === "string");
    if (!isPaths) throw new Error(`Expected the container ${path} to list the paths of its contents, but it lists ${JSON.stringify(contents)}.`);
    return contents;
}

function containerAt(blueprint: BlueprintJson, path: string): Entry {
    const container = blueprint[path]?.[CONTAINER];
    if (container === undefined) throw new Error(`Expected the blueprint to hold a container at ${path}, but it holds none.`);
    return container;
}

function containerEntry(container: Entry): Record<string, Entry> {
    return { [CONTAINER]: container };
}
