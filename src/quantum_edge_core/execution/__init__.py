"""Canonical execution helpers, FullMarketContext, BingX VST Adapter, and Execution Bridge."""

from quantum_edge_core.contracts.lean import FullMarketContext
from quantum_edge_core.execution.analytics_enricher import compute_market_analytics
from quantum_edge_core.execution.bingx_intent import (
    OrderIntent,
    build_bingx_order_params,
)
from quantum_edge_core.execution.bingx_vst_adapter import (
    cancel_vst_open_orders,
    create_bingx_vst_client,
    extract_instrument_specs,
    fetch_full_vst_context,
    fetch_vst_status,
    is_vst_sandbox_client,
    to_ccxt_swap_symbol,
)
from quantum_edge_core.execution.full_market_context import (
    build_full_market_context,
    serialize_for_llm,
)
from quantum_edge_core.execution.market_context_serializer import (
    MarketContextSerializer,
    SerializedMarketPayload,
)
from quantum_edge_core.execution.harness_bridge import (
    HarnessBridge,
    PaperExchangeClient,
)
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import (
    ALLOWED_FSM_TRANSITIONS,
    OrderLedger,
    OrderThesisFSMStore,
    OrderThesisState,
)
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.position_sizer import (
    ConvictionPositionSizer,
    SizingResult,
)
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import (
    SymbolSpec,
    VenueProfile,
    build_venue_profile,
)

__all__ = [
    "ALLOWED_FSM_TRANSITIONS",
    "ConvictionPositionSizer",
    "FullMarketContext",
    "HarnessBridge",
    "LeanExecutor",
    "LeanRiskGuard",
    "MarketContextSerializer",
    "OrderIntent",
    "OrderLedger",
    "OrderThesisFSMStore",
    "OrderThesisState",
    "PaperExchangeClient",
    "PositionProtectionWatcher",
    "RiskConfig",
    "SerializedMarketPayload",
    "SizingResult",
    "SymbolSpec",
    "VenueProfile",
    "build_bingx_order_params",
    "build_full_market_context",
    "build_venue_profile",
    "cancel_vst_open_orders",
    "compute_market_analytics",
    "create_bingx_vst_client",
    "extract_instrument_specs",
    "fetch_full_vst_context",
    "fetch_vst_status",
    "is_vst_sandbox_client",
    "serialize_for_llm",
    "to_ccxt_swap_symbol",
]

from .order_ledger import LockAccountingSnapshot, LockLedgerV1

from .analytics_enricher import WeightedWelfordVWAP, compute_causal_vbp_poc_swings, classify_pava_liqmap_distance
from .risk_guard import compute_adaptive_hedge_trigger_bps, evaluate_anti_knife_entry_gate

from quantum_edge_core.lock_bot.ddn import LockDDNConfig, LockDDNController, LockPolicyValidator, LockOrderPlanV4
