"""Provider-agnostic escalation of hard regions to a stronger model (design §4.4–§4.7).

No network code lives here: only types, pricing, estimates, budget, stores, overlays and a
deterministic mock provider. Real adapters are a later package.
"""

from .budget import Budget, BudgetConfig, BudgetExceeded
from .estimate import Estimate, EstimateConfig, RequestEstimate, estimate
from .overlay import Overlay, OverlayStore, resolve_overlays
from .pricing import (
    ImageTokenRule, NoValidPrice, PriceBook, PriceEntry, UnknownModel, image_tokens,
    load_pricebook, price_for, resolve,
)
from .providers import (
    MockProvider, Provider, SubmitNotAccepted, get_provider, register, registered,
)
from .results import ResultStore
from .runner import (
    EscalationRunError, IncompleteFetch, ProviderProtocolError, UnresolvedReservations,
    run_escalation,
)
from .models import (
    OUTPUT_SCHEMAS, PROMPT_VERSION, TASK_OF_KIND, BasedOn, EscalationRequest,
    EscalationResult, ImageRef, SubmitHandle, Task, Usage, requests_from_manifest,
)

__all__ = [
    "Task", "TASK_OF_KIND", "PROMPT_VERSION", "OUTPUT_SCHEMAS", "ImageRef", "BasedOn",
    "EscalationRequest", "Usage", "EscalationResult", "SubmitHandle",
    "requests_from_manifest",
    "ImageTokenRule", "PriceEntry", "PriceBook", "UnknownModel", "NoValidPrice",
    "load_pricebook", "resolve", "price_for", "image_tokens",
    "EstimateConfig", "RequestEstimate", "Estimate", "estimate",
    "BudgetConfig", "BudgetExceeded", "Budget", "ResultStore",
    "Overlay", "OverlayStore", "resolve_overlays",
    "Provider", "MockProvider", "register", "get_provider", "registered",
    "SubmitNotAccepted", "run_escalation", "EscalationRunError",
    "UnresolvedReservations", "ProviderProtocolError", "IncompleteFetch",
]
