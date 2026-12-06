from ..types import Vector, Floating


class RadarObservation[T: (Floating, Vector)]:

    def __init__(
        self, epoch: T, range: Floating, azimuth: Floating, elevation: Floating
    ) -> None:
        self.epoch = epoch
        self.range = range
        self.azimuth = azimuth
        self.elevation = elevation

        return None
