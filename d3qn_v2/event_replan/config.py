from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Experiment:
    freeze_hours: float = 2.0
    max_vessels: int = 128
    qc_policy: str = "max_available"
    fixed_qc: int = 2

    def __post_init__(self):
        if not math.isfinite(self.freeze_hours) or self.freeze_hours < 0:
            raise ValueError("freeze_hours must be nonnegative")
        for name in ("max_vessels", "fixed_qc"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.qc_policy not in ("max_available", "fixed", "proportional"):
            raise ValueError("QC policy must be max_available, fixed or proportional")

    def record(self):
        return asdict(self)


def paper_audit(settings):
    """Published learning settings, with the active QC extension stated clearly."""
    result = settings.audit()
    result["implementation_assumptions"] = [line for line in result["implementation_assumptions"]
                                           if not line.startswith("QC count and occupied duration are fixed")]
    result["operational_extensions"] = [
        "QC count is assigned by a predefined rule, never by the Q-network.",
        "Unfrozen unberthed durations are recomputed as setup + crane_hours / allocated_QC.",
        "Started and N-hour committed bookings retain their QC until actual release observations.",
        "Padded stable ship slots, presence mask, old/current plan and ETA context extend the paper state.",
        "Paper grid+wait actions and Eq.31 reward are retained; no chain/empty-box candidate head.",
    ]
    return result
