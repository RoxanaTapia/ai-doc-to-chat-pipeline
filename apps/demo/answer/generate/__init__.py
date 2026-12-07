"""Phase D, generate: answer from context, usage caps, and failure copy.

Front door for the generate stage. Code outside this folder imports only from here.
"""

from .errors import anthropic_user_reason, hosted_user_reason
from .generate_step import (
    active_provider_for_errors,
    generate_answer,
    generation_failure_reason,
)
from .usage_caps import (
    DEFAULT_DAILY_CAP,
    DEFAULT_VISITOR_HOURLY_CAP,
    ModelCallPermit,
    UsageStore,
    begin_model_call,
    daily_cap,
    reset_usage_store,
    usage_store,
    visitor_address,
    visitor_hourly_cap,
    visitor_key,
)

__all__ = [
    "DEFAULT_DAILY_CAP",
    "DEFAULT_VISITOR_HOURLY_CAP",
    "ModelCallPermit",
    "UsageStore",
    "active_provider_for_errors",
    "anthropic_user_reason",
    "begin_model_call",
    "daily_cap",
    "generate_answer",
    "generation_failure_reason",
    "hosted_user_reason",
    "reset_usage_store",
    "usage_store",
    "visitor_address",
    "visitor_hourly_cap",
    "visitor_key",
]
