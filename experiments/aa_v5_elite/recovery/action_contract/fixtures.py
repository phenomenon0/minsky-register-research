"""Invented unit tests only. The registry is independent of proposed actions."""

from types import MappingProxyType

from contract import Action, Practice, Step, require

ROUTES = MappingProxyType({
    "practice/first": ("P012", 3),
    "practice/finished": ("P438", 7),
    "practice/retry": ("P205", 4),
})


def replay(case):
    """Check the request and every observation against an independent tiny world."""
    require(case.key in ROUTES, "Unknown practice case")
    parcel, chute = ROUTES[case.key]
    require(case.user == f"Deliver parcel {parcel}.", "Unregistered request")
    inspected = delivered = False
    for step in case.history:
        require(not delivered and step.action.parcel == parcel, "Wrong parcel or already done")
        if step.action.name == "inspect":
            require(not inspected, "Repeated inspection")
            observed = f"chute={chute}"
            inspected = True
        else:
            require(inspected and step.action.name == "route", "Missing inspection")
            delivered = step.action.chute == chute
            observed = "delivered" if delivered else "rejected"
        require(step.observation == observed, "Unverified tool result")
    if delivered:
        return Action("STOP")
    if not inspected:
        return Action("inspect", parcel)
    return Action("route", parcel, chute)


EXAMPLES = (
    (Practice("practice/first", "Deliver parcel P012."), Action("inspect", "P012")),
    (Practice("practice/finished", "Deliver parcel P438.", (
        Step(Action("inspect", "P438"), "chute=7"),
        Step(Action("route", "P438", 7), "delivered"),
    )), Action("STOP")),
    (Practice("practice/retry", "Deliver parcel P205.", (
        Step(Action("inspect", "P205"), "chute=4"),
        Step(Action("route", "P205", 9), "rejected"),
    )), Action("route", "P205", 4)),
)
