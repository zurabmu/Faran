import type { InstancedBufferAttribute, InstancedInterleavedBuffer } from "three";

/**
 * Prepares the buffers of three.js objects for upload to the GPU.
 */
export const buffers = {
    /**
     * Marks the first `floats` values of a buffer for upload to the GPU on the next render.
     */
    markWritten(buffer: InstancedBufferAttribute | InstancedInterleavedBuffer, { floats }: { floats: number }): void {
        const nothingWritten = floats === 0;
        if (nothingWritten) return;
        buffer.clearUpdateRanges();
        buffer.addUpdateRange(0, floats);
        buffer.needsUpdate = true;
    },
};
