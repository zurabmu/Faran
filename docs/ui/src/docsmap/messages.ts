/**
 * The parts of the docs map that the planner needs, in field units with y pointing up.
 */
export interface NavigationLayout {
    readonly width: number;
    readonly height: number;
    readonly places: readonly (readonly [number, number])[];
    readonly obstacles: readonly { readonly center: readonly [number, number]; readonly radius: number }[];
    readonly start: { readonly x: number; readonly y: number; readonly heading: number };
}
