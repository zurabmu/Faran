class canvas:
    @staticmethod
    def frame_count(visualization: str) -> int:
        """Returns the number of frames in a visualization saved by the canvas renderer."""
        _, *frames = visualization.splitlines()
        return len(frames)
