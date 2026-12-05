import type { BlueprintJson } from "@rerun-io/web-viewer";
import { describe, expect, it } from "vitest";
import { stackedLayout } from "@/replay/viewer/layout";

describe("stacked replay layout", () => {
    it("stacks the columns from top to bottom with their shares", () => {
        const stacked = stackedLayout(sceneBesideSideColumn());

        expect(stacked["/container/root"]).toEqual({
            ContainerBlueprint: { container_kind: "Vertical", contents: ["/view/scene", "/container/side"], row_shares: [3, 2], visible: true },
        });
    });

    it("shows the views of the side column in one row of tabs", () => {
        const stacked = stackedLayout(sceneBesideSideColumn());

        expect(stacked["/container/side"]).toEqual({
            ContainerBlueprint: {
                container_kind: "Tabs",
                contents: ["/view/legend", "/view/info", "/view/progress", "/view/errors"],
                visible: true,
                active_tab: "/view/legend",
            },
        });
        expect(stacked["/container/charts"]).toBeUndefined();
    });

    it("keeps the views", () => {
        const layout = sceneBesideSideColumn();

        const stacked = stackedLayout(layout);

        expect(stacked["/view/progress"]).toEqual(layout["/view/progress"]);
    });

    it("fails when the views are not in columns", () => {
        const layout = { ...sceneBesideSideColumn(), "/container/root": container({ container_kind: "Vertical", contents: ["/view/scene"], row_shares: [1] }) };

        expect(() => stackedLayout(layout)).toThrow("/container/root");
    });
});

function sceneBesideSideColumn(): BlueprintJson {
    return {
        "/viewport": { ViewportBlueprint: { root_container: "root", auto_layout: false } },
        "/container/root": container({ container_kind: "Horizontal", contents: ["/view/scene", "/container/side"], col_shares: [3, 2] }),
        "/container/side": container({ container_kind: "Vertical", contents: ["/view/legend", "/view/info", "/container/charts"], row_shares: [1.35, 1, 3] }),
        "/container/charts": container({ container_kind: "Tabs", contents: ["/view/progress", "/view/errors"], active_tab: "/view/progress" }),
        "/view/scene": view("2D"),
        "/view/legend": view("2D"),
        "/view/info": view("TextDocument"),
        "/view/progress": view("TimeSeries"),
        "/view/errors": view("TimeSeries"),
    };
}

function container(fields: Record<string, unknown>): Record<string, Record<string, unknown>> {
    return { ContainerBlueprint: { visible: true, ...fields } };
}

function view(kind: string): Record<string, Record<string, unknown>> {
    return { ViewBlueprint: { class_identifier: kind } };
}
