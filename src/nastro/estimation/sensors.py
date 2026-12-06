from ..types import Vector, Floating, CartesianPosition


class Limits:

    min: Floating
    max: Floating


class Radar:

    def __init__(
        self,
        coordinates: CartesianPosition,
        range_range: tuple[Floating, Floating],
        elevation_range: tuple[Floating, Floating],
        azimuth_range: tuple[Floating, Floating],
        horizontal_FOV: tuple[Floating, Floating],
        vertical_FOV: tuple[Floating, Floating],
    ) -> None:

        self.coordinates = coordinates
        self.rho_lims = Limits(*range_range)
        self.el_lims = Limits(*elevation_range)
        self.az_lims = Limits(*azimuth_range)
        self.hfov_lims = Limits(*horizontal_FOV)
        self.vfov_lims = Limits(*vertical_FOV)

        return None
